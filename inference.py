import argparse
import os
import time
from datetime import datetime

import numpy as np
import torch
import xarray as xr
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

from pangu_power.era5_data import utils_data
from pangu_power.era5_data.config import cfg
from pangu_power.finetune.finetune_power import create_dataloader, ddp_setup
from pangu_power.finetune.finetune_windparks import (
    create_single_windpark_dataloader,
)
from pangu_power.models.train_power import load_land_sea_mask, model_inference_power


def main():
    """
    This script is used to run inference on the trained models.
    The forecast is being made over the whole domain of the ERA5 data.
    Afterwards one can crop the forecast to the desired domain, such as the real windparks or europe.
    The reason being, its easier for interpretability and visualization.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/Lucca_Upsample_Patch/24/models/best_model.pth",
        help="Path to saved model checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/forecast_output",
        help="Directory to save outputs",
    )
    parser.add_argument(
        "--filename",
        type=str,
        default="Test_new_loader",
        help="Filename to save outputs",
    )
    parser.add_argument(
        "--num_batches", type=int, default=5, help="Number of batches to process"
    )
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume adding to existing zarr file instead of overwriting",
    )
    parser.add_argument(
        "--use_windpark_indices",
        action="store_true",
        default=True,
        help="Use real data if true, else synthetic data",
    )
    parser.add_argument(
        "--start_time",
        type=str,
        default="20220101",
        help="Start date for inference dataset in format YYYYMMDD",
    )
    parser.add_argument(
        "--end_time",
        type=str,
        default="20221231",
        help="End date for inference dataset in format YYYYMMDD",
    )
    parser.add_argument(
        "--frequency",
        type=str,
        default="24h",
        help="Sampling frequency for inference dataset (e.g., '6h', '12h', '24h')",
    )
    args = parser.parse_args()
    try:
        if args.dist:
            rank, world_size, local_rank = ddp_setup()
        else:
            rank = 0
            world_size = 1
            local_rank = 0
    except RuntimeError as e:
        print(f"Distributed setup failed: {e}")
        exit(1)

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    model = torch.load(args.model_path, map_location=device, weights_only=False)
    if args.dist:
        model = DDP(model, device_ids=[local_rank])

    model.to(device)
    model.eval()

    # Sync before all processes start
    if args.dist:
        torch.distributed.barrier()

    start_time = time.time()

    # Create test dataloader
    if args.use_windpark_indices:
        test_loader = create_single_windpark_dataloader(
            args.start_time,
            args.end_time,
            shuffle=False,
            freq=args.frequency,
            use_new_era5_path=True,
            rank=rank,
            world_size=world_size,
            pin_memory=True,
        )
        print(f"Test loader created with {len(test_loader)} batches")
    else:
        test_loader = create_dataloader(
            args.start_time,
            args.end_time,
            args.frequency,
            cfg.PG.HORIZON,
            1,  # Batch size
            False,  # No shuffle for inference
            args.dist,
        )

    if rank == 0:
        if args.resume:
            out_path = os.path.join(args.output_dir, args.filename + ".zarr")
            existing_ds = xr.open_zarr(out_path)
            existing_timestamps = set(existing_ds.time.values)
            timesteps_to_add = test_loader.dataset.keys
            common_timesteps = set(timesteps_to_add).intersection(existing_timestamps)
            already_initialized = True
            print(
                f"Resuming inference. Found {len(common_timesteps)} existing timestamps in {out_path}"
            )
            if len(common_timesteps) > 0:
                raise ValueError(
                    f"Some timestamps already exist in {out_path}. Please remove them or resume with a different filename."
                )
        else:
            already_initialized = False
            out_path = os.path.join(
                args.output_dir, args.filename + "_" + str(int(time.time())) + ".zarr"
            )

    lsm_expanded = load_land_sea_mask(device)
    # Used for valid_count when synthetic data (no windpark mask)
    lsm_sum = lsm_expanded.sum().item()

    aux_constants = utils_data.loadAllConstants(device=device)
    lat = test_loader.dataset.era5_surface["latitude"].values
    lon = test_loader.dataset.era5_surface["longitude"].values

    for batch_id, batch in enumerate(test_loader):
        if batch_id >= args.num_batches:
            break

        if args.use_windpark_indices:
            (
                input_upper,
                input_surface,
                _,
                target_power,
                _,
                _,
                periods,
                _input_mask,
                output_mask,
            ) = batch
        else:
            (
                input_upper,
                input_surface,
                _,
                target_power,
                _,
                _,
                periods,
            ) = batch
            output_mask = None

        print(
            f"Inference batch {batch_id} out of {min(len(test_loader), args.num_batches) - 1} batches"
        )
        input_upper = input_upper.to(device)
        input_surface = input_surface.to(device)
        target_power = target_power.to(device)
        B = input_upper.shape[0]

        # Per-sample valid counts (or zeros if no mask provided)
        if output_mask is not None:
            output_mask_tensor = torch.as_tensor(
                output_mask, device=device
            )  # (B, H, W) or (B, 1, H, W)
            mask_dims = output_mask_tensor.dim()
            # collapse spatial dims, keep batch
            mask_sum_tensor = (
                output_mask_tensor.view(B, -1).sum(dim=1).to(torch.int64)
            )  # (B,)
        else:
            mask_sum_tensor = torch.zeros(B, dtype=torch.int64, device=device)

        forecast = model_inference_power(
            model, input_upper, input_surface, aux_constants
        )

        forecast_np = forecast.squeeze().detach().cpu().numpy()
        target_np = target_power.squeeze().detach().cpu().numpy()

        timestamp = periods[1][0]
        timestamp_np = np.datetime64(datetime.strptime(timestamp, "%Y%m%d%H"), "ns")
        timestamp_int = timestamp_np.astype("datetime64[ns]").astype("int64")
        timestamp_tensor = torch.tensor(timestamp_int, dtype=torch.int64, device=device)

        forecast_tensor = torch.from_numpy(forecast_np).to(device)
        target_tensor = torch.from_numpy(target_np).to(device)

        gathered_forecasts = [
            torch.zeros_like(forecast_tensor) for _ in range(world_size)
        ]
        gathered_targets = [torch.zeros_like(target_tensor) for _ in range(world_size)]
        gathered_timestamps = [
            torch.zeros_like(timestamp_tensor) for _ in range(world_size)
        ]
        gathered_mask_sums = [
            torch.zeros_like(mask_sum_tensor) for _ in range(world_size)
        ]

        if args.dist:
            torch.distributed.barrier()
            torch.distributed.all_gather(gathered_forecasts, forecast_tensor)
            torch.distributed.all_gather(gathered_targets, target_tensor)
            torch.distributed.all_gather(gathered_timestamps, timestamp_tensor)
            torch.distributed.all_gather(gathered_mask_sums, mask_sum_tensor)
        else:
            gathered_forecasts[0] = forecast_tensor
            gathered_targets[0] = target_tensor
            gathered_timestamps[0] = timestamp_tensor
            gathered_mask_sums[0] = mask_sum_tensor

        if rank == 0:
            for i in range(world_size):
                f_np = gathered_forecasts[i].detach().cpu().numpy()
                t_np = gathered_targets[i].detach().cpu().numpy()
                ts = np.datetime64(
                    int(gathered_timestamps[i].detach().cpu().item()), "ns"
                )
                if output_mask is not None:
                    valid_count_val = int(gathered_mask_sums[i].detach().cpu().item())
                else:
                    valid_count_val = lsm_sum

                batch_ds = xr.Dataset(
                    {
                        "forecast": (
                            ["time", "lat", "lon"],
                            np.expand_dims(f_np, axis=0),
                        ),
                        "target": (
                            ["time", "lat", "lon"],
                            np.expand_dims(t_np, axis=0),
                        ),
                        # number of valid gridpoints used for loss at this timestamp
                        "valid_count": (
                            ["time"],
                            np.array([valid_count_val], dtype=np.int64),
                        ),
                    },
                    coords={
                        "time": np.array([ts]),
                        "lat": lat,
                        "lon": lon,
                    },
                )

                if not already_initialized:
                    batch_ds.to_zarr(out_path, mode="w")
                    already_initialized = True
                else:
                    batch_ds.to_zarr(
                        out_path, mode="a", append_dim="time", consolidated=True
                    )

    if rank == 0:
        end_time = time.time()
        print(f"Inference time: {end_time - start_time} seconds")
        print(f"Saved Zarr dataset to {out_path}")

    if args.dist:
        torch.distributed.barrier()

    print(f"[RANK {rank}] Inference complete.")
    if args.dist:
        destroy_process_group()


if __name__ == "__main__":
    main()
