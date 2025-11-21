"""Simple runner for the EasyUQ method on power forecasts.

This version expects forecasts and targets stored as Zarr files produced by
``inference.py``. It fits EasyUQ on a single grid point and plots the resulting
quantile estimates.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr
from pangu_power.era5_data.config import cfg
from pangu_power.era5_data.utils_data import loadLandSeaMask
import multiprocessing as mp
import time


def load_zarr_data(
    path: str,
    train_start_year: int,
    train_end_year: int,
    test_start_year: int,
    test_end_year: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Load forecast/target data from a Zarr file and split using time selection.

    Returns train and test arrays based on year ranges using xarray .sel(time=slice(...)).

    Args:
        path (str): Path to the Zarr dataset.
        train_start_year (int): Inclusive start year for training slice.
        train_end_year (int): Inclusive end year for training slice.
        test_start_year (int): Inclusive start year for test slice.
        test_end_year (int): Inclusive end year for test slice.

    Returns:
        tuple: (
            forecasts_train, targets_train, forecasts_test, targets_test,
            time_train, time_test, lat, lon
        )
    """
    ds = xr.open_zarr(path).sortby("time")

    if "forecast" not in ds or "target" not in ds:
        raise ValueError(f"Missing 'forecast' or 'target' in dataset at {path}")

    train_start = f"{train_start_year}-01-01"
    train_end = f"{train_end_year}-12-31"
    test_start = f"{test_start_year}-01-01"
    test_end = f"{test_end_year}-12-31"

    ds_train = ds.sel(time=slice(train_start, train_end))
    ds_test = ds.sel(time=slice(test_start, test_end))

    forecasts_train = ds_train["forecast"].values
    targets_train = ds_train["target"].values
    forecasts_test = ds_test["forecast"].values
    targets_test = ds_test["target"].values

    if forecasts_train.shape[1:] != targets_train.shape[1:]:
        raise ValueError(
            "Train forecast and target arrays must have the same lat/lon shape"
        )
    if forecasts_test.shape[1:] != targets_test.shape[1:]:
        raise ValueError(
            "Test forecast and target arrays must have the same lat/lon shape"
        )

    time_train = ds_train["time"].values
    time_test = ds_test["time"].values
    lat = ds["lat"].values
    lon = ds["lon"].values

    return (
        forecasts_train,
        targets_train,
        forecasts_test,
        targets_test,
        time_train,
        time_test,
        lat,
        lon,
    )


def run_easyuq_gridwise(
    forecasts_train: np.ndarray,
    targets_train: np.ndarray,
    forecasts_test: np.ndarray,
    targets_test: np.ndarray,
    lat_idx: int,
    lon_idx: int,
    q_steps: float = 0.001,
    quantiles: list[float] = [0.005, 0.05, 0.25, 0.75, 0.95, 0.995],
) -> tuple:
    """
    Run EasyUQ on all grid points where the land-sea mask (LSM) is 1.
    Returns a dictionary mapping (lat_idx, lon_idx) to quantile predictions.

    Args:
        forecasts (np.ndarray): Forecast data with shape (time, lat, lon).
        targets (np.ndarray): Target data with shape (time, lat, lon).
        lsm (xr.DataArray): Land-sea mask with 1 = sea, 0 = land, NaN = outside Europe.
        split_idx (int): Index to split data into training and testing sets.
        quantiles (np.ndarray): Quantile levels for prediction.

    Returns:
        dict: {(lat_idx, lon_idx): np.ndarray of quantile predictions}
    """
    x_train = forecasts_train[:, lat_idx, lon_idx]
    y_train = targets_train[:, lat_idx, lon_idx]
    x_test = forecasts_test[:, lat_idx, lon_idx]
    y_test = targets_test[:, lat_idx, lon_idx]
    global count
    count += 1

    try:
        if np.all(y_train == y_train[0]):
            print(
                f"Skipping grid point ({lat_idx}, {lon_idx}) due to constant target values.",
                y_train,
            )
            return None
        model = idr(y_train, pd.DataFrame(x_train))
        pred = model.predict(pd.DataFrame(x_test))
        exp = get_expected_value(pred, q_steps)
        sd = get_standard_deviation(pred, exp, q_steps)
        crps = np.array(pred.crps(y_test))
        q_pred = pred.qpred(quantiles=quantiles)  # shape: (n_test_times, n_quantiles)
        pit_vals = pred.pit(y_test)
        print(
            f"Successfully ran EasyUQ on grid point ({lat_idx}, {lon_idx}), {count} / {number_of_grid_points/10} grid points processed"
        )
        return (
            exp.astype(np.float32),
            sd.astype(np.float32),
            crps.astype(np.float32),
            q_pred.astype(np.float32),
            pit_vals.astype(np.float32),
            lat_idx,
            lon_idx,
        )
    except Exception as e:
        print(f"Error at grid point ({lat_idx}, {lon_idx}): {e}")

    return None


def load_lsm_for_easyuq(device: str = "cpu") -> np.ndarray:
    """
    Loads the land-sea mask used during inference, flipped and filled exactly as needed.
    Returns a 2D NumPy array [lat, lon] with values 1 (sea), 0 (land).
    """
    mask_tensor = loadLandSeaMask(
        device=device,
        mask_type="sea",
        fill_value=0,
    )
    return mask_tensor[0].cpu().numpy()  # remove batch dim, conv


def get_valid_lsm_indices(lsm: np.ndarray) -> list[tuple[int, int]]:
    """Efficiently find all (lat, lon) indices where LSM == 1."""
    return list(zip(*np.where(lsm == 1)))


def get_valid_windpark_indices(windpark_data: xr.Dataset) -> list[tuple[int, int]]:
    """
    -load all lat, lon pairs from the windpark data
    -convert the longitude to 0-360 format
    -find the nearest era5 grid point to the windpark
    -return the indices of those grid points
    """
    era5_data = xr.open_zarr(cfg.ERA5_PATH)
    # exclude messy/ noisy windparks from dataset
    excluded_windparks = cfg.REAL_WINDPARKS.EXCLUDE_WINDPARKS
    valid_windparks = [
        wp for wp in windpark_data.resource_mRID.values if wp not in excluded_windparks
    ]
    windpark_data = windpark_data.sel(resource_mRID=valid_windparks)
    lat = windpark_data.latitude.values
    lon = windpark_data.longitude.values
    lon = xr.where(lon < 0, lon + 360, lon)
    era5_lats = era5_data.latitude.values
    era5_lons = era5_data.longitude.values
    wp_to_grid = {}
    for i, (lat, lon) in enumerate(zip(lat, lon)):
        if not np.isnan(lat) and not np.isnan(lon):
            lat_idx = np.argmin(np.abs(era5_lats - lat))
            lon_idx = np.argmin(np.abs(era5_lons - lon))
            wp_to_grid[i] = (lat_idx, lon_idx)
    return set(wp_to_grid.values())  # return a set of unique grid points


def get_expected_value(prediction, q_steps=0.001):
    quantiles = np.arange(q_steps, 1, q_steps)
    quantile_pred = prediction.qpred(quantiles=quantiles)
    expected_value = (quantile_pred * q_steps).sum(axis=1)
    return expected_value


def get_standard_deviation(prediction, exp, q_steps=0.001):
    quantiles = np.arange(q_steps, 1, q_steps)
    quantile_pred = prediction.qpred(quantiles=quantiles)
    sd = np.sqrt(
        np.sum(
            np.power(quantile_pred - np.expand_dims(exp, axis=1), 2) * q_steps, axis=1
        )
    )
    return sd


def collect_result(result: tuple) -> None:
    """Collects the results from the multiprocessing pool and stores them in the results array.
    Args:
        result (tuple): Tuple containing the results, latitude and longitude.
    """
    global results, quantile_results
    exp, sd, crps, q_pred, lat, lon = result
    expected_len = results.shape[1]
    if exp.shape[0] != expected_len:
        print(
            f"Shape mismatch at ({lat}, {lon}): got {exp.shape[0]}, expected {expected_len}"
        )
        return
    results[0, :, lat, lon] = exp
    results[1, :, lat, lon] = sd
    results[2, :, lat, lon] = crps
    quantile_results[:, lat, lon, :] = q_pred


def worker_batch(args):
    (
        forecasts_train,
        targets_train,
        forecasts_test,
        targets_test,
        batch_indices,
        q_steps,
        quantiles,
    ) = args
    out = []
    for lat, lon in batch_indices:
        res = run_easyuq_gridwise(
            forecasts_train,
            targets_train,
            forecasts_test,
            targets_test,
            lat,
            lon,
            q_steps,
            quantiles,
        )
        if res is not None:
            out.append(res)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zarr_dir",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/forecast_output/real_data/lora_ups_r16_from_ups/Lucca_Upsample_Patch_1760622018.zarr",
        help="Directory containing forecast zarr files",
    )
    parser.add_argument("--train_start_year", type=int, default=2022)
    parser.add_argument("--train_end_year", type=int, default=2022)
    parser.add_argument("--test_start_year", type=int, default=2023)
    parser.add_argument("--test_end_year", type=int, default=2023)
    parser.add_argument(
        "--q_steps", type=float, default=0.01, help="Quantile steps for EasyUQ"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/uncertainty_approaches/easyuq/real_data",
        help="Output directory",
    )
    parser.add_argument(
        "--use_windpark_indices",
        action="store_true",
        default=True,
        help="Use windpark indices instead of all valid LSM indices",
    )

    args = parser.parse_args()
    from isodisreg import (
        idr,
    )  # only import idr here to avoid sbatch issues when importing functions to other files.

    (
        forecasts_train,
        targets_train,
        forecasts_test,
        targets_test,
        time_train,
        time_test,
        latitudes,
        longitudes,
    ) = load_zarr_data(
        args.zarr_dir,
        args.train_start_year,
        args.train_end_year,
        args.test_start_year,
        args.test_end_year,
    )
    test_steps = len(time_test)
    results = np.zeros((3, test_steps, 721, 1440), dtype=np.float32)
    quantiles = [
        0.005,
        0.05,
        0.25,
        0.75,
        0.95,
        0.995,
    ]  # to later calc PI_90 = q_95 - q_05 and PI_50 = q_75 - q_25...
    # Separate array for quantiles: (test_steps, lat, lon, n_quantiles)
    quantile_results = np.zeros(
        (test_steps, 721, 1440, len(quantiles)), dtype=np.float32
    )
    pit_arr = np.full((test_steps, 721, 1440), np.nan, dtype=np.float32)
    count = 0
    t1 = time.time()

    valid_lsm_indices = get_valid_lsm_indices(load_lsm_for_easyuq(device="cpu"))
    if args.use_windpark_indices:
        windpark_indices = get_valid_windpark_indices(
            xr.open_zarr(cfg.REAL_WINDPARKS.DATA_PATH)
        )
        grid_indices = list(set(windpark_indices) & set(valid_lsm_indices))
    else:
        grid_indices = valid_lsm_indices
    number_of_grid_points = len(grid_indices)
    print(f"Running EasyUQ on {number_of_grid_points} grid points")
    n_proc = int(len(os.sched_getaffinity(0)))
    print(f"Running EasyUQ on {n_proc} processes")

    batches = np.array_split(grid_indices, 10)
    print(f"Running EasyUQ on {len(batches)} batches")
    jobs = [
        (
            forecasts_train,
            targets_train,
            forecasts_test,
            targets_test,
            batch,
            args.q_steps,
            quantiles,
        )
        for batch in batches
    ]

    with mp.Pool(n_proc) as pool:
        all_results = pool.map(worker_batch, jobs)

    # flatten and fill your results array
    for batch in all_results:
        for exp, sd, crps, q_pred, pit_vals, lat, lon in batch:
            results[0, :, lat, lon] = exp
            results[1, :, lat, lon] = sd
            results[2, :, lat, lon] = crps
            quantile_results[:, lat, lon, :] = q_pred
            pit_arr[:, lat, lon] = pit_vals

    t2 = time.time()
    print(f"Time taken: {t2 - t1} seconds")

    test_times = time_test

    # build an xarray Dataset
    ds_uq = xr.Dataset(
        {
            "uq_exp": (("time", "lat", "lon"), results[0]),
            "uq_sd": (("time", "lat", "lon"), results[1]),
            "uq_crps": (("time", "lat", "lon"), results[2]),
            "uq_quantiles": (("time", "lat", "lon", "quantile"), quantile_results),
            "pit": (("time", "lat", "lon"), pit_arr),
        },
        coords={
            "time": test_times,
            "lat": latitudes,
            "lon": longitudes,
            "quantile": quantiles,
        },
    )

    # write it out
    ds_uq.to_zarr(
        os.path.join(args.output_dir, "easyuq_ups_r16_from_ups.zarr"),
        mode="w",
        consolidated=True,
    )

    print(
        f"Saved EasyUQ results to {os.path.join(args.output_dir, 'easyuq_ups_r16_from_ups.zarr')}"
    )
