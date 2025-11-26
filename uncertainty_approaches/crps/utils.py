"""
This script is mainly for visualizations of the CRPS data used in .ipynb files.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from uncertainty_approaches.easyuq.run_euq import (
    get_valid_lsm_indices,
    load_lsm_for_easyuq,
)
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, BoundaryNorm
import matplotlib as mpl

rc_docfonts = {
    "text.usetex": True,  # use LaTeX for all text
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,  # do not set up fonts via fontspec
    # use LaTeX default serif fonts for layout
    "font.family": "serif",
    "font.serif": [],  # clear font lists so LaTeX uses Computer Modern
    "font.sans-serif": [],  # avoid DejaVu/CM Sans fallback
}
OKABE_ITO = {
    "oiBlack": "#000000",
    "oiOrange": "#E69F00",
    "oiSky": "#56B4E9",
    "oiGreen": "#009E73",
    "oiYellow": "#F0E442",
    "oiBlue": "#0072B2",
    "oiVermillion": "#D55E00",
    "oiPurple": "#CC79A7",
    "oiGrey": "#252525",
}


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
    if hasattr(data, "values"):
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


def _roll_and_crop_to_europe(array_like, use_windpark_mask=False):
    """
    Roll global grid to Europe view and crop to Europe extent.
    Works for 2D (lat, lon) and 3D (time, lat, lon) arrays.
    """
    if not use_windpark_mask:
        rolled = np.roll(array_like, shift=88, axis=-1)  # longitude
        rolled = np.roll(rolled, shift=-70, axis=-2)  # latitude
        rolled = rolled[..., 0:185, 0:271]
    else:
        rolled = np.roll(array_like, shift=88, axis=-1)  # longitude
        rolled = np.roll(rolled, shift=-70, axis=-2)  # latitude
        rolled = rolled[..., 40:110, 40:150]
    return rolled


def _build_global_masks(valid_lsm_indices, windpark_indices=None):
    """
    Build global masks (721 x 1440) for water/land and optional windparks.
    Returns (land_mask_global, water_mask_global, windpark_mask_global)
    """
    water_mask_global = np.zeros((721, 1440), dtype=bool)
    for lat, lon in valid_lsm_indices:
        water_mask_global[lat, lon] = True
    land_mask_global = ~water_mask_global

    windpark_mask_global = np.zeros((721, 1440), dtype=bool)
    if windpark_indices is not None:
        for lat, lon in windpark_indices:
            windpark_mask_global[lat, lon] = True

    return land_mask_global, water_mask_global, windpark_mask_global


def _prepare_europe_masks(valid_lsm_indices, windpark_indices=None):
    """
    Create cropped Europe masks for water and (optional) windparks.
    Returns (water_mask_europe, windpark_mask_europe_or_None)
    """
    _, water_mask_global, windpark_mask_global = _build_global_masks(
        valid_lsm_indices, windpark_indices
    )
    water_mask_europe = _roll_and_crop_to_europe(
        water_mask_global, use_windpark_mask=True
    )
    windpark_mask_europe = (
        _roll_and_crop_to_europe(windpark_mask_global, use_windpark_mask=True)
        if windpark_indices is not None
        else None
    )
    return water_mask_europe, windpark_mask_europe


def _prepare_europe_data_no_mask(data):
    """
    Prepare Europe data without applying land masking (keeps all values).
    Accepts xarray.DataArray or numpy.ndarray with dims (time, lat, lon).
    """
    data_np = data.values if hasattr(data, "values") else data
    return _roll_and_crop_to_europe(data_np, use_windpark_mask=True)


def visualize_crps_europe(
    crps_data,
    valid_lsm_indices,
    time_idx=None,
    save_path=None,
    vmin=None,
    vmax=None,
    dataset=None,
    windpark_indices=None,
    water_color="#08306b",
    windpark_cmap="viridis",
    synth_cmap="viridis",
    discrete_cmap=None,
    discrete_labels=None,
):
    """
    Visualize CRPS data over Europe with land in white.
    Default: color CRPS at sea (land white), just like before.
    If windpark_indices are provided: water is a fixed color; windparks get their
    own color scale and colorbar that does not interfere with land/water colors.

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
        Manual colorbar limits for windparks (if used) or CRPS map (default mode)
    dataset : xarray.Dataset, optional
        Original dataset to extract actual date from time coordinate
    windpark_indices : list[(lat, lon)], optional
        Indices of real windpark grid cells (global 721x1440 grid)
    water_color : str, optional
        Fixed color for water background when windpark overlay is used
    windpark_cmap : str, optional
        Matplotlib colormap name for windpark overlay
    """
    with mpl.rc_context(rc_docfonts):
        # Overlay mode when windpark indices provided
        if windpark_indices is not None:
            europe_full = _prepare_europe_data_no_mask(crps_data)
            water_mask_europe, windpark_mask_europe = _prepare_europe_masks(
                valid_lsm_indices, windpark_indices
            )

            if time_idx is not None:
                plot_data_full = europe_full[time_idx]
                if dataset is not None and hasattr(dataset, "time"):
                    try:
                        actual_date = pd.to_datetime(
                            dataset.time.values[time_idx]
                        ).strftime("%Y-%m-%d")
                        title = f"CRPS across Europe (Windparks) ({actual_date})"
                        filename_suffix = f"_{actual_date}_windparks"
                    except:
                        title = (
                            f"CRPS across Europe (Windparks) (Time-Index: {time_idx})"
                        )
                        filename_suffix = f"_time{time_idx}_windparks"
                else:
                    title = f"CRPS across Europe (Windparks) (Time-Index: {time_idx})"
                    filename_suffix = f"_time{time_idx}_windparks"
            else:
                plot_data_full = np.mean(europe_full, axis=0)
                title = (
                    "Mean CRPS across Europe (Windparks; Land in White, Water fixed)"
                )
                filename_suffix = "_mean_windparks"

            water_base = np.full_like(plot_data_full, np.nan)
            water_base[water_mask_europe] = 0.0
            cmap_water = ListedColormap([water_color])
            cmap_water.set_bad("#f0f0f0")

            windpark_overlay = np.full_like(plot_data_full, np.nan)
            if windpark_mask_europe is not None:
                windpark_overlay[windpark_mask_europe] = plot_data_full[
                    windpark_mask_europe
                ]

            windpark_values = windpark_overlay[~np.isnan(windpark_overlay)]
            if windpark_values.size > 0:
                if vmin is None:
                    vmin = np.nanmin(windpark_values)
                if vmax is None:
                    vmax = np.nanmax(windpark_values)
            else:
                if vmin is None:
                    vmin = np.nanmin(plot_data_full)
                if vmax is None:
                    vmax = np.nanmax(plot_data_full)

            fig, ax = plt.subplots(1, 1, figsize=(5, 3), dpi=300)
            ax.imshow(
                water_base,
                cmap=cmap_water,
                origin="upper",
                interpolation="none",
                zorder=0,
            )
            cmap_wind = plt.colormaps[windpark_cmap].copy()
            try:
                cmap_wind.set_bad((1.0, 1.0, 1.0, 0.0))
            except Exception:
                cmap_wind.set_bad("white")
            plot = ax.imshow(
                windpark_overlay,
                cmap=cmap_wind,
                origin="upper",
                vmin=vmin,
                vmax=vmax,
                interpolation="none",
                zorder=1,
            )
            ax.set_title(title, fontsize=14)
            plt.colorbar(plot, ax=ax, fraction=0.0325, pad=0.03)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.tight_layout()
            if save_path:
                fig.savefig(
                    save_path,
                    backend="pgf",
                    dpi=300,
                    bbox_inches="tight",
                )
                print(f"Plot gespeichert: {save_path}")
            plt.show()

            n_land = np.sum(~water_mask_europe)
            n_water = np.sum(water_mask_europe)
            n_windparks = (
                np.sum(windpark_mask_europe) if windpark_mask_europe is not None else 0
            )
            mean_wind = np.nanmean(windpark_overlay)
            min_wind = (
                np.nanmin(windpark_overlay)
                if np.any(~np.isnan(windpark_overlay))
                else np.nan
            )
            max_wind = (
                np.nanmax(windpark_overlay)
                if np.any(~np.isnan(windpark_overlay))
                else np.nan
            )
            print(f"Statistics for Europe Plot (Windparks):")
            print(f"  Land-Pixel (white): {n_land}")
            print(f"  Water-Pixel (fixed color): {n_water}")
            print(f"  Windpark-Pixel (color-scaled): {n_windparks}")
            print(f"  Mean CRPS (Windparks): {mean_wind:.6f}")
            print(f"  Min CRPS (Windparks): {min_wind:.6f}")
            print(f"  Max CRPS (Windparks): {max_wind:.6f}")
            print(f"  Used windpark colorbar range: {vmin:.6f} to {vmax:.6f}")
            return windpark_overlay

        # Default mode (original behavior)
        crps_europe = prepare_europe_with_landmask(crps_data, valid_lsm_indices)
        if time_idx is not None:
            plot_data = crps_europe[time_idx]
            if dataset is not None and hasattr(dataset, "time"):
                try:
                    actual_date = pd.to_datetime(
                        dataset.time.values[time_idx]
                    ).strftime("%Y-%m-%d")
                    title = f"CRPS across Europe ({actual_date})"
                    filename_suffix = f"_{actual_date}"
                except:
                    title = f"CRPS across Europe (Time-Index: {time_idx})"
                    filename_suffix = f"_time{time_idx}"
            else:
                title = f"CRPS across Europe (Time-Index: {time_idx})"
                filename_suffix = f"_time{time_idx}"
        else:
            plot_data = np.mean(crps_europe, axis=0)
            title = "Mean CRPS across Europe (Land in White)"
            filename_suffix = "_mean"
        fig, ax = plt.subplots(1, 1, figsize=(5, 3), dpi=300)

        if discrete_cmap is not None:
            cmap = discrete_cmap
            cmap.set_bad("white")
            if vmin is None:
                vmin = np.nanmin(plot_data)
            if vmax is None:
                vmax = np.nanmax(plot_data)
            if discrete_labels is not None:
                n_bins = len(discrete_labels)
                boundaries = np.linspace(vmin - 0.5, vmax + 0.5, n_bins + 1)
                norm = BoundaryNorm(boundaries, n_bins, clip=True)
                plot = ax.imshow(plot_data, cmap=cmap, norm=norm, origin="upper")
                cbar = plt.colorbar(plot, ax=ax, fraction=0.0325, pad=0.03)
                cbar.set_ticks(np.arange(len(discrete_labels)))
                cbar.set_ticklabels(discrete_labels)
            else:
                plot = ax.imshow(
                    plot_data, cmap=cmap, origin="upper", vmin=vmin, vmax=vmax
                )
                plt.colorbar(plot, ax=ax, fraction=0.0325, pad=0.03, label="")
        else:
            try:
                cmap = synth_cmap.copy()
            except Exception:
                cmap = plt.colormaps[synth_cmap].copy()
            cmap.set_bad("white")
            if vmin is None:
                vmin = np.nanmin(plot_data)
            if vmax is None:
                vmax = np.nanmax(plot_data)
            plot = ax.imshow(plot_data, cmap=cmap, origin="upper", vmin=vmin, vmax=vmax)
            plt.colorbar(plot, ax=ax, fraction=0.0325, pad=0.03, label="")
        # ax.set_title(title, fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.tight_layout()
        if save_path:
            fig.savefig(
                save_path,
                backend="pgf",
                dpi=300,
                bbox_inches="tight",
            )
            print(f"Plot gespeichert: {save_path}")
        plt.show()
        n_nan = np.sum(np.isnan(plot_data))
        n_valid = np.sum(~np.isnan(plot_data))
        mean_crps = np.nanmean(plot_data)
        min_crps = np.nanmin(plot_data)
        max_crps = np.nanmax(plot_data)
        print(f"Statistics for Europe Plot:")
        print(f"  Number of NaN values (Land): {n_nan}")
        print(f"  Number of valid values (Sea): {n_valid}")
        print(f"  Mean CRPS (Sea): {mean_crps:.6f}")
        print(f"  Min CRPS (Sea): {min_crps:.6f}")
        print(f"  Max CRPS (Sea): {max_crps:.6f}")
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
    print(
        f"  Mean ± 2*std:        vmin={np.mean(valid_data) - 2*np.std(valid_data):.4f}, vmax={np.mean(valid_data) + 2*np.std(valid_data):.4f}"
    )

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
    plt.hist(crps_data, bins=50, alpha=0.7, color="skyblue", edgecolor="black")
    plt.xlabel("CRPS Value")
    plt.ylabel("Frequency")
    plt.title("CRPS Distribution (Linear Scale)")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.hist(crps_data, bins=50, alpha=0.7, color="lightcoral", edgecolor="black")
    plt.xlabel("CRPS Value")
    plt.ylabel("Frequency")
    plt.title("CRPS Distribution (Log Scale)")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
