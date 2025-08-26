import os
import time
import argparse
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from isodisreg import idr
from pangu_power.era5_data.config import cfg
from uncertainty_approaches.easyuq.run_euq import load_zarr_data, load_lsm_for_easyuq, get_valid_lsm_indices, get_valid_windpark_indices
import multiprocessing as mp

def run_pit_gridwise(
    forecasts: np.ndarray,
    targets: np.ndarray,
    lat_idx: int,
    lon_idx: int,
    split_idx: int,
) -> tuple[np.ndarray,int,int]:
    """
    Fit IDR on the first `split_idx` times and return the PIT values
    on the remaining test‐times for this single gridpoint.
    """
    try:
        x = forecasts[:, lat_idx, lon_idx]
        y = targets[:, lat_idx, lon_idx]

        # train/test split
        y_train, y_test = y[:split_idx], y[split_idx:]
        x_train, x_test = x[:split_idx], x[split_idx:]

        # if constant targets, skip
        if np.all(y_train == y_train[0]):
            return None

        # fit & predict
        model = idr(y_train, pd.DataFrame({"fore": x_train}))
        preds = model.predict(pd.DataFrame({"fore": x_test}))

        # preds.pit returns an array length len(y_test)
        pit_vals = preds.pit(y_test)

        return pit_vals.astype(np.float32), lat_idx, lon_idx
            
    except Exception as e:
        print(f"Error at grid point ({lat_idx}, {lon_idx}): {e}")
        return None


def worker_pit_batch(args):
    forecasts, targets, batch_idx, split_idx = args
    out = []
    for i, (lat, lon) in enumerate(batch_idx):
        if i % 10 == 0:  # Progress indicator
            print(f"  Batch progress: {i}/{len(batch_idx)}")
        
        res = run_pit_gridwise(forecasts, targets, lat, lon, split_idx)
        if res is not None:
            out.append(res)
    
    print(f"Worker completed: {len(out)} successful results out of {len(batch_idx)}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--zarr_dir",    type=str,   default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/forecast_output/inference_patch_lora_6h.zarr")
    p.add_argument("--split_ratio", type=float, default=0.5)
    p.add_argument("--n_batches",   type=int,   default=16)
    p.add_argument("--output_dir",  type=str,   default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/uncertainty_approaches/easyuq/real_data")
    args = p.parse_args()

    # 1) load data
    forecasts, targets = load_zarr_data(args.zarr_dir)
    T, n_lat, n_lon = forecasts.shape
    split_idx     = int(args.split_ratio * T)
    test_length   = T - split_idx

    # 2) pick only windpark points that are on sea according to LSM
    lsm = load_lsm_for_easyuq(device="cpu")
    valid_lsm_indices = get_valid_lsm_indices(lsm)
    windpark_indices = get_valid_windpark_indices(xr.open_zarr(cfg.REAL_WINDPARKS.DATA_PATH))
    indices = [idx for idx in windpark_indices if idx in valid_lsm_indices]
    print(f"{len(indices)} windpark sea‐points to process")

    # 3) prepare multiprocessing batches
    batches = np.array_split(indices, args.n_batches)
    jobs    = [(forecasts, targets, b, split_idx) for b in batches]
    pit_arr = np.full((test_length, n_lat, n_lon), np.nan, dtype=np.float32)

    # 4) run in parallel
    t0 = time.time()
    with mp.Pool() as pool:
        results = pool.map(worker_pit_batch, jobs)
    print("Done in", time.time()-t0, "s")

    # 5) aggregate
    print("Aggregating results...")
    total_processed = 0
    for batch_idx, batch in enumerate(results):
        print(f"Batch {batch_idx}: {len(batch)} results")
        for pit_vals, lat, lon in batch:
            pit_arr[:, lat, lon] = pit_vals
            total_processed += 1
    print(f"Total processed grid points: {total_processed}")
    print(f"NaN values in pit_arr: {np.sum(np.isnan(pit_arr))}")
    print(f"Valid values in pit_arr: {np.sum(~np.isnan(pit_arr))}")

    # 6) plot a PIT histogram
    # flat = pit_arr.flatten()
    # flat = flat[~np.isnan(flat)]
    # plt.hist(flat, bins=20, range=(0,1), density=True, edgecolor="k", alpha=0.7)
    # plt.axhline(1.0, color="r", linestyle="--", label="ideal uniform")
    # plt.title("PIT Histogram")
    # plt.xlabel("PIT")
    # plt.ylabel("Density")
    # plt.legend()
    # plt.tight_layout()
    # plt.show()

    # 7) (optionally) save the raw PITs out as a zarr
    ds = xr.Dataset(
        {"pit": (("time","lat","lon"), pit_arr)},
        coords={
          "time": xr.open_zarr(args.zarr_dir)["time"][split_idx:],
          "lat":  xr.open_zarr(args.zarr_dir)["lat"],
          "lon":  xr.open_zarr(args.zarr_dir)["lon"],
        }
    )
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.output_dir, f"easyuq_pit_{timestamp}.zarr")
    ds.to_zarr(out_path, mode="w", consolidated=True)
    print(f"saved EasyUQ-PIT results to {out_path}")