#!/usr/bin/env python3
"""
Utility script to analyze and visualize CRPS results from Zarr files.
"""

import sys
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import datetime

# Add project root to path
sys.path.append('/home/hk-project-ftp/ls4711/pangu-power-uncertainty')
from uncertainty_approaches.easyuq.run_euq import get_valid_lsm_indices, load_lsm_for_easyuq

def prepare_europe_with_landmask(data, valid_lsm_indices):
    """Cut out Europe area and set land points to NaN."""
    if hasattr(data, 'values'):
        data_np = data.values
    else:
        data_np = data
    
    masked_data = data_np.copy()
    
    # Create land-sea mask for the full grid
    land_mask = np.ones((721, 1440), dtype=bool)  # True = land
    for lat, lon in valid_lsm_indices:
        land_mask[lat, lon] = False  # False = sea
    
    # Apply mask to all time steps
    if len(masked_data.shape) == 3:  # (time, lat, lon)
        for t in range(masked_data.shape[0]):
            masked_data[t][land_mask] = np.nan
    else:  # (lat, lon)
        masked_data[land_mask] = np.nan
    
    # Cut out Europe area (like in utils.py prepare_europe)
    rolled_data = np.roll(masked_data, shift=88, axis=-1)  # longitude
    rolled_data = np.roll(rolled_data, shift=-70, axis=-2)  # latitude
    
    # Europe area
    europe_data = rolled_data[..., 0:185, 0:271]
    
    return europe_data

def analyze_crps_file(zarr_path, valid_lsm_indices):
    """Analyze CRPS results from a Zarr file."""
    print(f"Loading CRPS data from: {zarr_path}")
    
    # Load the data
    ds = xr.open_zarr(zarr_path)
    print(f"Dataset: {ds}")
    
    crps_data = ds['crps']
    
    # Basic statistics for all data
    print(f"\n=== Global CRPS Statistics ===")
    print(f"Shape: {crps_data.shape}")
    print(f"Total values: {crps_data.size}")
    print(f"Non-NaN values: {np.sum(~np.isnan(crps_data.values))}")
    print(f"NaN values (land): {np.sum(np.isnan(crps_data.values))}")
    
    # Statistics for sea points only
    sea_crps = crps_data.where(~np.isnan(crps_data))
    print(f"\n=== Sea Points CRPS Statistics ===")
    print(f"Mean: {float(sea_crps.mean()):.6f}")
    print(f"Std:  {float(sea_crps.std()):.6f}")
    print(f"Min:  {float(sea_crps.min()):.6f}")
    print(f"Max:  {float(sea_crps.max()):.6f}")
    
    # Time series statistics
    print(f"\n=== Temporal Statistics ===")
    time_mean_crps = sea_crps.mean(dim=['lat', 'lon'])
    print(f"Time-averaged CRPS range: {float(time_mean_crps.min()):.6f} to {float(time_mean_crps.max()):.6f}")
    print(f"Time-averaged CRPS mean: {float(time_mean_crps.mean()):.6f}")
    
    return ds, crps_data

def visualize_crps_europe(crps_data, valid_lsm_indices, time_idx=None, save_path=None):
    """Visualize CRPS over Europe."""
    # Prepare Europe data
    if time_idx is not None:
        plot_data = prepare_europe_with_landmask(crps_data[time_idx], valid_lsm_indices)
        title = f'CRPS over Europe (Time Index: {time_idx})'
        filename_suffix = f'_time{time_idx}'
    else:
        mean_data = crps_data.mean(dim='time')
        plot_data = prepare_europe_with_landmask(mean_data, valid_lsm_indices)
        title = 'Mean CRPS over Europe'
        filename_suffix = '_mean'
    
    # Create plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=300)
    
    # Colormap with NaN handling
    cmap = plt.colormaps['coolwarm'].copy()
    cmap.set_bad('white')  # Land points in white
    
    # Plot
    plot = ax.imshow(plot_data, cmap=cmap, origin='upper')
    ax.set_title(title, fontsize=14)
    plt.colorbar(plot, ax=ax, fraction=0.0325, pad=0.03, label='CRPS')
    
    # Remove axis ticks
    ax.set_xticks([])
    ax.set_yticks([])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(f"{save_path}/crps_europe{filename_suffix}.pdf", dpi=300, bbox_inches='tight')
        print(f"Plot saved: {save_path}/crps_random_noise_{filename_suffix}.pdf")
    
    plt.show()
    
    # Print statistics
    print(f"\nEurope Plot Statistics:")
    print(f"  NaN values (land): {np.sum(np.isnan(plot_data))}")
    print(f"  Valid values (sea): {np.sum(~np.isnan(plot_data))}")
    print(f"  Mean CRPS (sea): {np.nanmean(plot_data):.6f}")
    print(f"  Min CRPS (sea): {np.nanmin(plot_data):.6f}")
    print(f"  Max CRPS (sea): {np.nanmax(plot_data):.6f}")

def plot_time_series(crps_data, valid_lsm_indices):
    """Plot time series of spatially averaged CRPS."""
    # Calculate spatial mean for each time step (sea points only)
    sea_crps = crps_data.where(~np.isnan(crps_data))
    time_series = sea_crps.mean(dim=['lat', 'lon'])
    
    plt.figure(figsize=(12, 6))
    plt.plot(time_series.time, time_series, linewidth=1.5)
    plt.title('CRPS Time Series (Spatially Averaged over Sea Points)')
    plt.xlabel('Time')
    plt.ylabel('CRPS')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print(f"Time series statistics:")
    print(f"  Mean: {float(time_series.mean()):.6f}")
    print(f"  Std:  {float(time_series.std()):.6f}")
    print(f"  Min:  {float(time_series.min()):.6f}")
    print(f"  Max:  {float(time_series.max()):.6f}")

def main():
    # Configuration
    zarr_path = '/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/IFS_crps.zarr'
    save_path = '/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/'
    
    print("Loading land-sea mask...")
    lsm = load_lsm_for_easyuq(device="cpu")
    valid_lsm_indices = get_valid_lsm_indices(lsm)
    print(f"Valid sea points: {len(valid_lsm_indices)}")
    
    # Analyze the CRPS file
    ds, crps_data = analyze_crps_file(zarr_path, valid_lsm_indices)
    
    # Visualizations
    print(f"\n=== Creating Visualizations ===")
    
    # 1. Mean CRPS over Europe
    print("Creating mean CRPS visualization...")
    visualize_crps_europe(crps_data, valid_lsm_indices, save_path=save_path)
    
    # 2. CRPS for a specific time
    print("Creating single time CRPS visualization...")
    mid_time_idx = crps_data.shape[0] // 2
    visualize_crps_europe(crps_data, valid_lsm_indices, time_idx=mid_time_idx)
    
    # 3. Time series plot
    print("Creating time series plot...")
    plot_time_series(crps_data, valid_lsm_indices)

if __name__ == "__main__":
    main()