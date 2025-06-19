
"""Simple runner for the EasyUQ method on power forecasts.
 
This version expects forecasts and targets stored as Zarr files produced by
``inference.py``. It fits EasyUQ on a single grid point and plots the resulting
quantile estimates.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from isodisreg import idr
from pangu_power.era5_data.config import cfg
from pangu_power.era5_data.utils_data import loadLandSeaMask
from tqdm import tqdm


def load_zarr_data(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load forecast and target data from a Zarr file and return them as NumPy arrays.

    Args:
        path (str): Path to the Zarr dataset.

    Returns:
        tuple[np.ndarray, np.ndarray]: Forecast and target arrays with shape (time, lat, lon).
    """
    ds = xr.open_zarr(path)
    
    if "forecast" not in ds or "target" not in ds:
        raise ValueError(f"Missing 'forecast' or 'target' in dataset at {path}")

    forecasts = ds["forecast"].values  # (time, lat, lon)
    targets = ds["target"].values      # (time, lat, lon)

    if forecasts.shape != targets.shape:
        raise ValueError("Forecast and target arrays must have the same shape")

    return forecasts, targets


def run_easyuq_on_lsm_grid(
    forecasts: np.ndarray,
    targets: np.ndarray,
    lsm: xr.DataArray,
    split_idx: int,
    quantiles: np.ndarray = np.linspace(0.1, 0.9, 9),
) -> dict:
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
    results = {}
    failed = []

    for lat_idx in tqdm(range(lsm.shape[0]), desc="Latitudes"):
        for lon_idx in range(lsm.shape[1]):
            if lsm[lat_idx, lon_idx] != 1:
                continue

            x = forecasts[:, lat_idx, lon_idx]
            y = targets[:, lat_idx, lon_idx]

            x_train = x[:split_idx]
            y_train = y[:split_idx]
            x_test = x[split_idx:]

            try:
                model = idr(y_train, pd.DataFrame(x_train))
                pred = model.predict(pd.DataFrame(x_test))
                q_pred = pred.qpred(quantiles=quantiles)
                results[(lat_idx, lon_idx)] = q_pred
            except Exception as e:
                failed.append((lat_idx, lon_idx))
                continue
    print(f"Failed at {len(failed)} grid points")

    return results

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
    return mask_tensor[0].cpu().numpy()  # remove batch dim, convert to NumPy

def example_gridpoint_visualization(
    forecasts: np.ndarray,
    targets: np.ndarray,
    q_pred: np.ndarray,
    lat_idx: int,
    lon_idx: int,
    split_idx: int,
) -> None:
    plt.figure(figsize=(10, 5))
    t = np.arange(split_idx, split_idx + len(targets[split_idx:, lat_idx, lon_idx]))
    plt.plot(t, targets[split_idx:, lat_idx, lon_idx], label="True (Test)", color="black")
    plt.plot(t, forecasts[split_idx:, lat_idx, lon_idx], label="Forecast", color="blue")
    plt.plot(t, q_pred[:, 4], label="Median", color="orange")
    plt.fill_between(t, q_pred[:, 0], q_pred[:, 8], color="orange", alpha=0.3, label="80% CI")
    plt.title(f"EasyUQ on Grid Point ({lat_idx}, {lon_idx}) — Test Forecast")
    plt.xlabel("Timestep")
    plt.ylabel("Power")
    plt.legend()
    plt.tight_layout()
    plt.show()
    plt.savefig(f"uq_plot_lat{lat_idx}_lon{lon_idx}.png")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zarr_dir",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/forecast_output/forecasts_lsm_lora.zarr",
        help="Directory containing forecast zarr files",
    )
    parser.add_argument("--lat_idx", type=int, default=70)
    parser.add_argument("--lon_idx", type=int, default=0)
    parser.add_argument("--split_idx", type=int, default=150)
    parser.add_argument("--lsm_path", type=str, default=cfg.LSM_PATH, help="Optional: Path to land-sea mask zarr")

    args = parser.parse_args()
    # ToDo: later increase to the real dataset, for now just use the first 20 forecasts and targets
    forecasts, targets = load_zarr_data(args.zarr_dir)
    forecasts = forecasts[:20]
    targets = targets[:20]
            
    lsm = load_lsm_for_easyuq(device="cpu")  # shape [721, 1440]
    q_pred = run_easyuq_on_lsm_grid(
        forecasts, targets, lsm, split_idx=args.split_idx
    )
    print("quantile predictions:", q_pred)
    print(q_pred[(args.lat_idx, args.lon_idx)])
    example_gridpoint_visualization(
        forecasts, targets, q_pred, args.lat_idx, args.lon_idx, args.split_idx
    )

if __name__ == "__main__":
    main()

 