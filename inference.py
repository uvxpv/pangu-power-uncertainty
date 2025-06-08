import argparse
import os
import torch
from pangu_power.era5_data import utils, utils_data
from pangu_power.era5_data.config import cfg
from pangu_power.finetune.finetune_power import load_model, create_dataloader
from pangu_power.models.train_power import model_inference_power, calculate_loss
from pangu_power.finetune.finetune_power import set_model_device_recursively
from pangu_power.models.train_power import load_land_sea_mask
import xarray as xr
import numpy as np
from datetime import datetime
import torch.nn as nn

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/fformula2/24/models/best_model.pth", help="Path to saved model checkpoint")
    parser.add_argument("--output_dir", type=str, default="./forecast_output_lsm", help="Directory to save outputs")
    parser.add_argument("--num_batches", type=int, default=180, help="Number of batches to process")
    args = parser.parse_args()

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.load(args.model_path, map_location=device)
    model.to(device)
    model.eval()
    set_model_device_recursively(model, device)

    utils.mkdirs(args.output_dir)

    # Load data + constants
    test_loader = create_dataloader(
        cfg.PG.TEST.START_TIME,
        cfg.PG.TEST.END_TIME,
        cfg.PG.TEST.FREQUENCY,
        cfg.PG.TEST.BATCH_SIZE,
        shuffle=False,
    )

    aux_constants = utils_data.loadAllConstants(device=device)

    # Collect batch results
    forecast_list = []
    target_list = []
    timestamp_list = []
    loss_list = []

    for batch_id, batch in enumerate(test_loader):
        if batch_id >= args.num_batches:
            break

        (
            input_upper,
            input_surface,
            _,
            target_power,
            _,
            _,
            periods,
        ) = batch

        input_upper = input_upper.to(device)
        input_surface = input_surface.to(device)
        target_power = target_power.to(device)

        forecast = model_inference_power(model, input_upper, input_surface, aux_constants)
        lsm_expanded = load_land_sea_mask(forecast.device)
        forecast = forecast * lsm_expanded

        forecast_np = forecast.squeeze().detach().cpu().numpy()
        target_np = target_power.squeeze().detach().cpu().numpy()
        print(target_np[:, :][target_np[:, :] != 0])

        timestamp = periods[1][0]  # string

        forecast_list.append(forecast_np)
        target_list.append(target_np)
        timestamp_list.append(
            np.datetime64(datetime.strptime(timestamp, "%Y%m%d%H"))
        )

        loss = calculate_loss(forecast, target_power, nn.L1Loss(), lsm_expanded)
        print(f"Loss in batch {batch_id}: {loss.item()}")
        loss_list.append(loss.item())

    # print the loss of the model over the test data set average over all batches
    print(f"Loss over all batches: {np.mean(loss_list)}")

    #  Convert lists to array
    forecast_arr = np.stack(forecast_list)  # (N, 721, 1440)
    target_arr = np.stack(target_list)
    time_arr = np.array(timestamp_list)

    lat = np.linspace(-90, 90, 721)
    lon = np.linspace(0, 360, 1440)

    ds = xr.Dataset(
        {
            "forecast": (["time", "lat", "lon"], forecast_arr),
            "target": (["time", "lat", "lon"], target_arr),
        },
        coords={
            "time": time_arr,
            "lat": lat,
            "lon": lon,
        }
    )

    # Save to Zarr file
    out_path = os.path.join(args.output_dir, "forecasts.zarr")
    ds.to_zarr(out_path, mode="w")
    print(f"Saved Zarr to {out_path}")

    print("Inference complete.")
