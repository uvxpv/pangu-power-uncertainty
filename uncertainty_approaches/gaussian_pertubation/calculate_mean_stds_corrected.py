"""
Calculate mean standard deviations for ERA5 variables over year 2022.

This script computes the standard deviation for each ERA5 variable (both upper
and surface levels) across all spatial (lat, lon) and temporal dimensions for
the year 2022. The results are used for Gaussian perturbation in ensemble forecasting.
"""

import argparse
import xarray as xr
import numpy as np
from pangu_power.era5_data.config import cfg
import os


def load_era5_data(filepath: str):
    """
    Load ERA5 data from zarr file.

    Args:
        filepath: Path to ERA5 zarr file

    Returns:
        tuple: (era5_upper, era5_surface) xarray Datasets
    """
    era5_data = xr.open_zarr(filepath)

    # Check if we need to rename variables (for the old ERA5_PATH)
    if filepath == cfg.ERA5_PATH:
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
        era5_data = era5_data[list(variable_mapping.keys())].rename(variable_mapping)

    # Split into upper and surface variables
    upper_vars = ["z", "q", "t", "u", "v"]
    surface_vars = ["msl", "u10", "v10", "t2m"]
    era5_upper = era5_data[upper_vars]
    era5_surface = era5_data[surface_vars]

    return era5_upper, era5_surface


def calculate_mean_stds(era5_path: str, year: str = "2022", output_path: str = None):
    """
    Calculate mean standard deviations for ERA5 variables over a specific year.

    Args:
        era5_path: Path to ERA5 zarr file
        year: Year to calculate statistics for (default: "2022")
        output_path: Where to save the output zarr file
    """
    print(f"Loading ERA5 data from: {era5_path}")
    era5_upper, era5_surface = load_era5_data(era5_path)

    print(f"Filtering data for year {year}...")
    # Filter for the specified year
    era5_upper_year = era5_upper.sel(time=year)
    era5_surface_year = era5_surface.sel(time=year)

    print(f"Upper data shape: {era5_upper_year.dims}")
    print(f"Surface data shape: {era5_surface_year.dims}")
    print(f"Number of timesteps in {year}: {len(era5_upper_year.time)}")

    # Calculate standard deviations for upper variables
    # Upper variables have dimensions: (time, level, lat, lon)
    # We want std over (time, lat, lon) for each variable and level
    print("\nCalculating standard deviations for upper variables...")
    upper_stds = []
    for var in ["z", "q", "t", "u", "v"]:
        print(f"  Processing {var}...")
        # Calculate std over time, lat, lon dimensions
        var_std = (
            era5_upper_year[var].std(dim=["time", "latitude", "longitude"]).compute()
        )
        upper_stds.append(var_std.values)
        print(f"    Shape: {var_std.shape}, Sample values: {var_std.values[:3]}")

    # Stack into array of shape (5, 13) - 5 variables, 13 pressure levels
    upper_stds = np.stack(upper_stds, axis=0)
    print(f"\nUpper stds final shape: {upper_stds.shape}")

    # Calculate standard deviations for surface variables
    # Surface variables have dimensions: (time, lat, lon)
    # We want std over (time, lat, lon) for each variable
    print("\nCalculating standard deviations for surface variables...")
    surface_stds = []
    for var in ["msl", "u10", "v10", "t2m"]:
        print(f"  Processing {var}...")
        var_std = (
            era5_surface_year[var].std(dim=["time", "latitude", "longitude"]).compute()
        )
        surface_stds.append(var_std.values)
        print(f"    Value: {var_std.values}")

    # Stack into array of shape (4,) - 4 surface variables
    surface_stds = np.array(surface_stds)
    print(f"\nSurface stds final shape: {surface_stds.shape}")

    # Create xarray Dataset for saving
    print("\nCreating output dataset...")
    output_ds = xr.Dataset(
        {
            "upper_std": (["variable", "level"], upper_stds),
            "surface_std": (["surface_variable"], surface_stds),
        },
        coords={
            "variable": ["z", "q", "t", "u", "v"],
            "level": era5_upper_year.level.values,
            "surface_variable": ["msl", "u10", "v10", "t2m"],
        },
        attrs={
            "description": f"Mean standard deviations for ERA5 variables calculated over year {year}",
            "calculated_from": era5_path,
            "year": year,
            "upper_shape": "(5 variables, 13 pressure levels)",
            "surface_shape": "(4 variables,)",
            "dimensions_reduced": "time, latitude, longitude",
        },
    )

    # Save to zarr
    if output_path is None:
        output_path = f"mean_stds_{year}.zarr"

    print(f"\nSaving to: {output_path}")
    if os.path.exists(output_path):
        print(f"Removing existing file at {output_path}")
        import shutil

        shutil.rmtree(output_path)

    output_ds.to_zarr(output_path, mode="w")
    print(f"Successfully saved mean standard deviations to {output_path}")

    # Print summary statistics
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    print("\nUpper level standard deviations (5 variables x 13 levels):")
    for i, var in enumerate(["z", "q", "t", "u", "v"]):
        print(f"\n{var}:")
        print(f"  Min: {upper_stds[i].min():.6f}, Max: {upper_stds[i].max():.6f}")
        print(
            f"  Mean: {upper_stds[i].mean():.6f}, Median: {np.median(upper_stds[i]):.6f}"
        )

    print("\nSurface level standard deviations (4 variables):")
    for i, var in enumerate(["msl", "u10", "v10", "t2m"]):
        print(f"  {var}: {surface_stds[i]:.6f}")
    print("=" * 60)

    return output_ds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculate mean standard deviations for ERA5 variables"
    )
    parser.add_argument(
        "--era5_path",
        type=str,
        default=cfg.ERA5_PATH,
        help="Path to ERA5 zarr file (default: uses ERA5_PATH from config)",
    )
    parser.add_argument(
        "--years",
        type=list,
        default=["2019", "2020"],
        help="Years to calculate statistics for (default: ['2019', '2020'])",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/uncertainty_approaches/gaussian_pertubation/mean_stds_2019_2020_corrected.zarr",
        help="Output path for zarr file",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("ERA5 Mean Standard Deviations Calculator")
    print("=" * 60)
    print(f"ERA5 path: {args.era5_path}")
    print(f"Years: {args.years}")
    print(f"Output path: {args.output_path}")
    print("=" * 60)

    calculate_mean_stds(
        args.era5_path, args.years, args.output_path
    )  # TODO: change to args.year
