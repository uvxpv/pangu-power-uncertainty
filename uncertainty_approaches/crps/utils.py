import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def prepare_europe_with_landmask(data, valid_lsm_indices):
    """
    Cut out Europe area and set land points to NaN.
    data: xarray.DataArray or numpy.ndarray
    valid_lsm_indices: list
    Returns:
    --------
    europe_data: numpy.ndarray
    Europe area with land points set to NaN.
    """
    
    # if data ist a xarray DataArray , extract the values
    if hasattr(data, 'values'):
        data_np = data.values
    else:
        data_np = data
    
    # create a copy of the data
    masked_data = data_np.copy()
    
    # create a land-sea-mask for the entire grid
    # True = Land (will be NaN), False = Sea (keeps values)
    land_mask = np.ones((721, 1440), dtype=bool)
    
    # set all valid sea points to False (= Sea)
    for lat, lon in valid_lsm_indices:
        land_mask[lat, lon] = False
    
    # apply the land-sea-mask to all time steps
    for t in range(masked_data.shape[0]):
        masked_data[t][land_mask] = np.nan
    
    # cut out Europe (like in the original function)
    rolled_data = np.roll(masked_data, shift=88, axis=-1)  # longitude
    rolled_data = np.roll(rolled_data, shift=-70, axis=-2)  # latitude
    
    # cut out Europe (like in the original function)
    europe_data = rolled_data[..., 0:185, 0:271]
    
    return europe_data


def visualize_crps_europe(crps_data, valid_lsm_indices, time_idx=None, save_path=None, 
                          vmin=None, vmax=None, dataset=None):
    """
    Visualize CRPS data over Europe with land in white.
    Similar to the style of the visualize_all() function in utils.py.
    
    Parameters:
    -----------
    crps_data : xarray.DataArray or numpy.ndarray
        CRPS data with dimensions (time, lat, lon)
    valid_lsm_indices : list
        List of valid land-sea-mask indices for sea points
    time_idx : int, optional
        Specific time index to plot. If None, the average over all times is plotted
    save_path : str, optional
        Path to save the plot. If None, the plot is only displayed
    vmin, vmax : float, optional
        Manual colorbar limits. If None, uses data min/max
    dataset : xarray.Dataset, optional
        Original dataset to extract actual date from time coordinate
    """
    
    # prepare Europe data with land mask
    crps_europe = prepare_europe_with_landmask(crps_data, valid_lsm_indices)
    
    # prepare data for plot
    if time_idx is not None:
        plot_data = crps_europe[time_idx]
        
        # Get actual date if dataset is provided
        if dataset is not None and hasattr(dataset, 'time'):
            try:
                actual_date = pd.to_datetime(dataset.time.values[time_idx]).strftime('%Y-%m-%d')
                title = f'CRPS über Europa ({actual_date})'
                filename_suffix = f'_{actual_date}'
            except:
                title = f'CRPS über Europa (Zeit-Index: {time_idx})'
                filename_suffix = f'_time{time_idx}'
        else:
            title = f'CRPS über Europa (Zeit-Index: {time_idx})'
            filename_suffix = f'_time{time_idx}'
    else:
        plot_data = np.mean(crps_europe, axis=0)
        title = 'Mean CRPS über Europa (Land in Weiß)'
        filename_suffix = '_mean'
    
    # create plot with improved styling
    fig, ax = plt.subplots(1, 1, figsize=(5, 3), dpi=300)
    
    # colormap with NaN handling (land in white)
    cmap = plt.colormaps['coolwarm'].copy()
    cmap.set_bad('white')
    
    # Set colorbar limits
    if vmin is None:
        vmin = np.nanmin(plot_data)
    if vmax is None:
        vmax = np.nanmax(plot_data)
    
    # create plot with manual colorbar limits
    plot = ax.imshow(plot_data, cmap=cmap, origin='upper', vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=14)
    plt.colorbar(plot, ax=ax, fraction=0.0325, pad=0.03, label='CRPS')
    
    # remove axis ticks for clean appearance
    ax.set_xticks([])
    ax.set_yticks([])
    
    plt.tight_layout()
    
    # save if path is given
    if save_path:
        plt.savefig(f"{save_path}/crps_europe{filename_suffix}.pdf", dpi=300, bbox_inches='tight')
        print(f"Plot gespeichert: {save_path}/crps_europe{filename_suffix}.pdf")
    
    plt.show()
    
    # print statistics
    n_nan = np.sum(np.isnan(plot_data))
    n_valid = np.sum(~np.isnan(plot_data))
    mean_crps = np.nanmean(plot_data)
    min_crps = np.nanmin(plot_data)
    max_crps = np.nanmax(plot_data)
    
    print(f"Statistiken für Europa-Plot:")
    print(f"  Anzahl NaN-Werte (Land): {n_nan}")
    print(f"  Anzahl gültige Werte (Meer): {n_valid}")
    print(f"  Mean CRPS (nur Meer): {mean_crps:.6f}")
    print(f"  Min CRPS (nur Meer): {min_crps:.6f}")
    print(f"  Max CRPS (nur Meer): {max_crps:.6f}")
    print(f"  Used colorbar range: {vmin:.6f} to {vmax:.6f}")
    
    return plot_data


# Helper function to analyze CRPS distribution and suggest colorbar ranges
def analyze_crps_distribution(crps_data, percentiles=[5, 25, 50, 75, 95, 99]):
    """
    Analyze CRPS distribution to help choose good colorbar ranges.
    crps_data: numpy.ndarray
    percentiles: list of percentiles to calculate
    Returns:
    --------
    valid_data: numpy.ndarray
    """
    # Remove NaN values (land points)
    valid_data = crps_data[~np.isnan(crps_data)]
    
    print(f"CRPS Distribution Analysis:")
    print(f"  Total valid points: {len(valid_data):,}")
    print(f"  Mean: {np.mean(valid_data):.6f}")
    print(f"  Std:  {np.std(valid_data):.6f}")
    print(f"  Min:  {np.min(valid_data):.6f}")
    print(f"  Max:  {np.max(valid_data):.6f}")
    print(f"\nPercentiles:")
    
    for p in percentiles:
        value = np.percentile(valid_data, p)
        print(f"  {p:2d}%: {value:.6f}")
    
    # Suggest ranges
    p5, p95 = np.percentile(valid_data, [5, 95])
    p1, p99 = np.percentile(valid_data, [1, 99])
    
    print(f"\nSuggested colorbar ranges:")
    print(f"  Conservative (5-95%): vmin={p5:.4f}, vmax={p95:.4f}")
    print(f"  Liberal (1-99%):     vmin={p1:.4f}, vmax={p99:.4f}")
    print(f"  Mean ± 2*std:        vmin={np.mean(valid_data) - 2*np.std(valid_data):.4f}, vmax={np.mean(valid_data) + 2*np.std(valid_data):.4f}")
    
    return valid_data


def create_crps_histogram(crps_data):
    """
    To use inside the notebook.
    Create a histogram to visualize the distribution of CRPS data.
    crps_data: numpy.ndarray
    Returns:
    --------
    None
    """
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.hist(crps_data, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('CRPS Value')
    plt.ylabel('Frequency')
    plt.title('CRPS Distribution (Linear Scale)')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.hist(crps_data, bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
    plt.xlabel('CRPS Value')
    plt.ylabel('Frequency')
    plt.title('CRPS Distribution (Log Scale)')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
