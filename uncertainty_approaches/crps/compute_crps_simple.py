#!/usr/bin/env python3
"""
Simple script to compute CRPS for ensemble forecasts and save to Zarr.
Based on the random_noise_perturbation notebook approach.
"""

import os
import sys
sys.path.append('/home/hk-project-ftp/ls4711/pangu-power-uncertainty')
import numpy as np
import xarray as xr
import zarr
from dask.diagnostics import ProgressBar
import properscoring as ps
from datetime import datetime
import time
import pangu_power.era5_data.config as cfg
import argparse

# Add project root to path
from uncertainty_approaches.easyuq.run_euq import get_valid_lsm_indices, load_lsm_for_easyuq, get_valid_windpark_indices

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use_windpark_indices', type=bool, default=False)
    args = parser.parse_args()
    use_windpark_indices = args.use_windpark_indices
    
    # Configuration
    input_zarr = '/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/ifs-pertubation/IFS_1756565313.zarr'
    output_zarr = f'/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/real_data/IFS_{time.time()}_crps_windpark.zarr'
    # Create output directory
    os.makedirs(os.path.dirname(output_zarr), exist_ok=True)
    
    print("Loading ensemble forecast data...")
    ds = xr.open_zarr(input_zarr)
    print(f"Dataset: {ds}")
    
    # Get data and load all into memory for faster computation
    print("Loading data into memory...")
    forecast = ds['forecast'].load()  # (ensemble, time, lat, lon) - Load into memory
    target = ds['target'].load()      # (time, lat, lon) - Load into memory
    print("Data loaded into memory successfully!")
    
    print("Loading land-sea mask...")
    lsm = load_lsm_for_easyuq(device="cpu")
    lsm_indices = get_valid_lsm_indices(lsm)
    if use_windpark_indices:
        windpark_indices = get_valid_windpark_indices(xr.open_zarr(cfg.__C.REAL_WINDPARKS.DATA_PATH))
        # speed up using numpy
        valid_lsm_indices = [idx for idx in windpark_indices if idx in lsm_indices]
    else:
        valid_lsm_indices = lsm_indices
    print(f"Found {len(valid_lsm_indices)} valid sea points")
    
    # Use the same efficient approach as your notebook
    print("Extracting sea points only (like your notebook approach)...")
    
    # Stack spatial dimensions and extract sea points only
    fc_flat = forecast.stack(space=("lat", "lon"))   # (ensemble, time, space)
    obs_flat = target.stack(space=("lat", "lon"))    # (time, space)
    
    # Convert valid indices to flat indices
    n_lon = lsm.shape[1]   # 1440
    flat_idx = [ilat * n_lon + ilon for ilat, ilon in valid_lsm_indices]
    
    # Extract only sea points - this is much faster!
    fc_sea = fc_flat.isel(space=flat_idx)    # (ensemble, time, space_sea)
    obs_sea = obs_flat.isel(space=flat_idx)  # (time, space_sea)
    
    print(f"Computing CRPS only for {len(flat_idx)} sea points (instead of all {fc_flat.shape[-1]} points)...")
    
    # Compute CRPS only on sea points (much faster!)
    crps_sea = xr.apply_ufunc(
        lambda f, o: ps.crps_ensemble(o, f, axis=0),
        fc_sea,
        obs_sea,
        input_core_dims=[["ensemble"], []],
        output_core_dims=[[]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
        dask_gufunc_kwargs={"allow_rechunk": True}
    )
    
    print("Reconstructing full grid with land points as NaN...")
    # Reconstruct full grid: create full CRPS array and fill only sea points
    n_time, n_lat, n_lon = target.shape
    crps_full = np.full((n_time, n_lat, n_lon), np.nan, dtype=np.float32)
    
    # Fill sea points with computed CRPS values
    with ProgressBar():
        crps_sea_values = crps_sea.compute()  # Compute the sea CRPS values
    
    for i, (lat_idx, lon_idx) in enumerate(valid_lsm_indices):
        crps_full[:, lat_idx, lon_idx] = crps_sea_values[:, i]
    
    # Convert back to xarray with proper coordinates
    crps_masked = xr.DataArray(
        crps_full,
        dims=["time", "lat", "lon"],
        coords={
            "time": target.coords["time"],
            "lat": target.coords["lat"], 
            "lon": target.coords["lon"]
        }
    )
    
    # Add metadata
    crps_masked.attrs = {
        'long_name': 'Continuous Ranked Probability Score',
        'units': 'same as forecast variable',
        'description': 'CRPS computed from ensemble forecasts, land points set to NaN',
        'computation_date': datetime.now().isoformat(),
        'source_file': input_zarr,
        'valid_sea_points': len(valid_lsm_indices)
    }
    
    # Data is already computed, just assign
    print("Final CRPS data ready!")
    crps_computed = crps_masked
    
    # Create land-sea mask for output (True = sea, False = land)
    n_lat, n_lon = lsm.shape
    land_sea_mask = np.zeros((n_lat, n_lon), dtype=bool)  # False = land
    for lat_idx, lon_idx in valid_lsm_indices:
        land_sea_mask[lat_idx, lon_idx] = True  # True = sea
    
    # Create output dataset
    output_ds = xr.Dataset({
        'crps': crps_computed,
        'land_sea_mask': (['lat', 'lon'], land_sea_mask)  # True = sea, False = land
    })
    
    # Add global attributes
    output_ds.attrs = {
        'title': 'CRPS from Ensemble Forecasts',
        'source': 'Computed from ensemble forecasts using properscoring.crps_ensemble',
        'creation_date': datetime.now().isoformat(),
        'input_file': input_zarr,
        'land_points_masked': True
    }
    
    # Save to Zarr with compression
    print(f"Saving to {output_zarr}...")
    encoding = {
        'crps': {
            'compressor': zarr.Blosc(cname='zstd', clevel=3),
            'chunks': (1, 100, 100)
        },
        'land_sea_mask': {
            'compressor': zarr.Blosc(cname='zstd', clevel=3),
            'chunks': (100, 100)
        }
    }
    
    output_ds.to_zarr(output_zarr, mode='w', encoding=encoding)
    
    # Print statistics
    sea_crps = crps_computed.where(~np.isnan(crps_computed))
    print("\nCRPS Statistics (sea points only):")
    print(f"  Mean: {float(sea_crps.mean()):.6f}")
    print(f"  Std:  {float(sea_crps.std()):.6f}")
    print(f"  Min:  {float(sea_crps.min()):.6f}")
    print(f"  Max:  {float(sea_crps.max()):.6f}")
    
    print(f"\nSaved CRPS data to: {output_zarr}")
    print(f"Dataset shape: {crps_computed.shape}")
    
    # Verify the output
    print("\nVerifying output...")
    test_ds = xr.open_zarr(output_zarr)
    print(f"Saved dataset: {test_ds}")

if __name__ == "__main__":
    main()