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
    input_zarr = '/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/real_data/Perlin_1757839353_1.zarr'
    output_zarr = f'/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/real_data/Perlin_1757839353_1_crps.zarr'
    # Create output directory
    os.makedirs(os.path.dirname(output_zarr), exist_ok=True)
    
    ds = xr.open_zarr(input_zarr)
    
    # Get data and load all into memory for faster computation
    print("Loading data into memory...")
    forecast = ds['forecast'].load()  # (ensemble, time, lat, lon) - Load into memory
    target = ds['target'].load()      # (time, lat, lon) - Load into memory
    print("Data loaded into memory successfully!")
    
    lsm = load_lsm_for_easyuq(device="cpu")
    lsm_indices = get_valid_lsm_indices(lsm)
    if use_windpark_indices:
        windpark_indices = get_valid_windpark_indices(xr.open_zarr(cfg.__C.REAL_WINDPARKS.DATA_PATH))
        # speed up using numpy
        valid_lsm_indices = [idx for idx in windpark_indices if idx in lsm_indices]
    else:
        valid_lsm_indices = lsm_indices
    
    # Stack spatial dimensions and extract sea points only
    fc_flat = forecast.stack(space=("lat", "lon"))   # (ensemble, time, space)
    obs_flat = target.stack(space=("lat", "lon"))    # (time, space)
    
    # Convert valid indices to flat indices
    n_lon = lsm.shape[1]   # 1440
    flat_idx = [ilat * n_lon + ilon for ilat, ilon in valid_lsm_indices]
    
    # Extract only sea points - this is much faster!
    fc_sea = fc_flat.isel(space=flat_idx)    # (ensemble, time, space_sea)
    obs_sea = obs_flat.isel(space=flat_idx)  # (time, space_sea)
    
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
    
    # Reconstruct full grid: create full CRPS array and fill only sea points
    n_time, n_lat, n_lon = target.shape
    crps_full = np.full((n_time, n_lat, n_lon), np.nan, dtype=np.float32)
    
    # Fill sea points with computed CRPS values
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
    
    crps_masked.attrs = {
        'long_name': 'Continuous Ranked Probability Score',
        'units': 'same as forecast variable',
        'description': 'CRPS computed from ensemble forecasts, land points set to NaN',
        'computation_date': datetime.now().isoformat(),
        'source_file': input_zarr,
        'valid_sea_points': len(valid_lsm_indices)
    }
    
    crps_computed = crps_masked
    
    # Create output dataset
    output_ds = xr.Dataset({'crps': crps_computed})
    
    # Add global attributes
    output_ds.attrs = {
        'title': 'CRPS from Ensemble Forecasts',
        'source': 'Computed from ensemble forecasts using properscoring.crps_ensemble',
        'creation_date': datetime.now().isoformat(),
        'input_file': input_zarr
    }
    
    # Save to Zarr with compression
    encoding = {
        'crps': {
            'compressor': zarr.Blosc(cname='lz4', clevel=5, shuffle=1),
            'chunks': (46, 91, 180)
        }
    }
    
    output_ds.to_zarr(output_zarr, mode='w', encoding=encoding)

if __name__ == "__main__":
    main()