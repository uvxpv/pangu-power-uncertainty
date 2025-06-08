import numpy as np
import pandas as pd
import os
from glob import glob
from isodisreg import idr
import matplotlib.pyplot as plt
import xarray as xr

def load_zarr_data(folder: str):
    forecast_list, target_list = [], []

    for path in sorted(glob(os.path.join(folder, "*.zarr"))):
        ds = xr.open_zarr(path)
        
        # Ensure forecast and target exist
        if "forecast" in ds and "target" in ds:
            forecast = ds["forecast"].values  # convert to NumPy
            target = ds["target"].values
            forecast_list.append(forecast)
            target_list.append(target)
        else:
            print(f"Warning: Skipping {path} (missing variables)")

    forecasts = np.stack(forecast_list, axis=0)  # shape: (N, 1, 721, 1440)
    targets = np.stack(target_list, axis=0)
    
    return forecasts, targets

def run_easyuq_gridwise(forecasts: np.ndarray, targets: np.ndarray, lat_idx: int, lon_idx: int, quantiles=np.linspace(0.1, 0.9, 9)):
    forecast = forecasts[:, lat_idx, lon_idx]
    target = targets[:, lat_idx, lon_idx]

    model = idr(target, pd.DataFrame(forecast))
    pred = model.predict(pd.DataFrame(forecast))

    q_pred = pred.qpred(quantiles=quantiles)
    return q_pred  # shape (N, len(quantiles))

def example_gridpoint_visualization(forecasts, targets, q_pred, lat_idx, lon_idx):
    plt.figure(figsize=(10, 5))
    t = np.arange(len(forecasts))
    plt.plot(t, targets[:, lat_idx, lon_idx], label="True", color='black')
    plt.plot(t, forecasts[:, lat_idx, lon_idx], label="Forecast", color='blue')
    plt.plot(t, q_pred[:, 1], label="Median", color='orange')
    plt.fill_between(t, q_pred[:, 0], q_pred[:, 2], color='orange', alpha=0.3, label="80% CI")
    plt.title(f"EasyUQ for Grid Point ({lat_idx}, {lon_idx})")
    plt.xlabel("Timestep")
    plt.ylabel("Power")
    plt.legend()
    plt.tight_layout()
    # plt.savefig(f"uq_plot_lat{lat_idx}_lon{lon_idx}.png")
    # print(f"Plot saved as uq_plot_lat{lat_idx}_lon{lon_idx}.png")

if __name__ == "__main__":
    zarr_folder = "./forecast_output"  # adapt this path
    forecasts, targets = load_zarr_data(zarr_folder)
    N = 50
    lat_dim = 721
    lon_dim = 1440

    # Simulate point forecasts with some structure
    forecasts = np.random.rand(N, lat_dim, lon_dim) * 0.5  # scale to power range
    targets = forecasts + np.random.normal(loc=0, scale=0.1, size=(N, lat_dim, lon_dim))  # add noise

    # Choose a test location (e.g., Germany ~ lat_idx=360, lon_idx=720)
    lat_idx = 360
    lon_idx = 720

    q_pred = run_easyuq_gridwise(forecasts, targets, lat_idx, lon_idx)
    # print the shape of the predicted quantiles for one grid point
    print(q_pred[0])
    example_gridpoint_visualization(forecasts, targets, q_pred, lat_idx, lon_idx)

