import argparse
import os
import torch
from pangu_power.era5_data import utils, utils_data
from pangu_power.era5_data.config import cfg
from pangu_power.era5_data.utils import create_ifs_dataloader
from pangu_power.finetune.finetune_power import ddp_setup
from pangu_power.models.train_power import model_inference_power, calculate_loss, load_land_sea_mask
import xarray as xr
import numpy as np
from datetime import datetime
import torch.nn as nn
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import time

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/fformula2-lora/24/models/best_model.pth", help="Path to saved model checkpoint")
    parser.add_argument("--output_dir", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output", help="Directory to save outputs")
    parser.add_argument("--num_batches", type=int, default=2, help="Number of batches to process")
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    args = parser.parse_args()
    time_start = time.time()
    already_initialized = False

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


    model = torch.load(args.model_path, map_location=device)
    if args.dist:
        model = DDP(model, device_ids=[local_rank])
        
    model.to(device)
    model.eval()
    if rank == 0:
        utils.mkdirs(args.output_dir)

    # Sync before all processes start
    if args.dist:
        torch.distributed.barrier()
    # Load data + constants
    test_loader = create_ifs_dataloader(
        horizon=24,
        batch_size=1,
        shuffle=False,
        distributed=args.dist, 
    )
    lat = test_loader.dataset.lat
    lon = test_loader.dataset.lon

    # Rank 0 initializes output
    if rank == 0:
        out_path = os.path.join(args.output_dir, f"IFS_{int(time.time())}.zarr")
        if os.path.exists(out_path):
            print(f"Removing previous output at {out_path}")
            import shutil
            shutil.rmtree(out_path)

    aux_constants = utils_data.loadAllConstants(device=device)

    for batch_id, batch in enumerate(test_loader):
        if batch_id >= args.num_batches:
            break
        print("Data loaded")
            
        input_upper, input_surface, _, target_power, _, _, periods = batch

        # remove the leading batch‐size=1 dim
        input_upper   = input_upper.squeeze(0)   # → (50, 5, 13, 721, 1440)
        input_surface = input_surface.squeeze(0) # → (50, 4, 721, 1440)
        target_power  = target_power.squeeze(0)  # → (1, 721, 1440)

        ensemble_size = input_upper.shape[0] 


        input_upper = input_upper.to(device)
        input_surface = input_surface.to(device)
        target_power = target_power.to(device)
        print("After squeeze:",
          input_upper.shape,
          input_surface.shape,
          target_power.shape)
        print("input_upper shape before", input_upper.shape)
        print("input_surface shape before", input_surface.shape)
        print("target_power shape before", target_power.shape)
        timestamp_np = np.datetime64(datetime.strptime(periods[1][0], "%Y%m%d%H"), 'ns')

        timestamp_int = timestamp_np.astype('datetime64[ns]').astype('int64')
        timestamp_tensor = torch.tensor(timestamp_int, dtype=torch.int64, device=device)


        forecast_list = []
        for m in range(ensemble_size):
            print(f"[RANK {rank}] Batch {batch_id} ensemble {m} done.")
            inp_u = input_upper[m:m+1]
            inp_s = input_surface[m:m+1]
            print("input_upper shape", inp_u.shape)
            print("input_surface shape", inp_s.shape)
            f = model_inference_power(model, inp_u, inp_s, aux_constants)
            forecast_list.append(f.squeeze(0))
        forecast = torch.stack(forecast_list, dim=0)  # [50,lat,lon]

        lsm_expanded = load_land_sea_mask(forecast.device)
        forecast_tensor = forecast * lsm_expanded

        target_tensor   = target_power.squeeze(0)

        gathered_forecasts = [torch.zeros_like(forecast_tensor) for _ in range(world_size)]
        gathered_targets = [torch.zeros_like(target_tensor) for _ in range(world_size)]
        gathered_timestamps = [torch.zeros_like(timestamp_tensor) for _ in range(world_size)]

        # Sync
        if args.dist:
            torch.distributed.barrier()

        torch.distributed.all_gather(gathered_forecasts, forecast_tensor)
        torch.distributed.all_gather(gathered_targets, target_tensor)
        torch.distributed.all_gather(gathered_timestamps, timestamp_tensor)

        # Only rank 0 writes
        if rank == 0:
            for r in range(world_size):
                fc_block = gathered_forecasts[r].cpu().numpy()     # shape (50,lat,lon)
                tgt      = gathered_targets[r].cpu().numpy()     # shape (lat,lon)
                ts_i     = gathered_timestamps[r].cpu().item()      # int64
                ts0      = np.datetime64(ts_i, "ns")
                print("ts0", ts0)   
                print("fc_block", fc_block.shape)
                print("tgt", tgt.shape)
                print("tgt[None]", tgt[None].shape)


                batch_ds = xr.Dataset(
                    {
                    "forecast": (["ensemble","time","lat","lon"],
                                fc_block),   
                    "target":   (["time","lat","lon"],
                                tgt[None]),
                    },
                    coords={
                    "ensemble": np.arange(ensemble_size),
                    "time":     [ts0],
                    "lat":      lat,
                    "lon":      lon,
                    },
                )
                if not already_initialized:
                    batch_ds.to_zarr(out_path, mode="w") # we overwrite files if the same output directory is used
                    already_initialized = True
                else:
                    batch_ds.to_zarr(out_path, mode="a", append_dim="time", consolidated=True)

        print(f"[RANK {rank}] Batch {batch_id} done.")
    # Done
    if rank == 0:
        print(f"Saved Zarr dataset to {out_path}")

    time_end = time.time()
    print(f"[RANK {rank}] Time taken: {time_end - time_start:.2f}s")
    if args.dist:
        destroy_process_group()
