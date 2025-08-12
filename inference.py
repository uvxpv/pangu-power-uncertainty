import argparse
import os
import torch
from pangu_power.era5_data import utils, utils_data
from pangu_power.era5_data.config import cfg
from pangu_power.finetune.finetune_power import create_dataloader
from pangu_power.models.train_power import model_inference_power, calculate_loss, load_land_sea_mask
import xarray as xr
import numpy as np
from datetime import datetime
import torch.nn as nn
from pangu_power.finetune.finetune_power import ddp_setup
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/fformula2-lora/24/models/best_model.pth", help="Path to saved model checkpoint")
    parser.add_argument("--output_dir", type=str, default="./forecast_output", help="Directory to save outputs")
    parser.add_argument("--num_batches", type=int, default=1, help="Number of batches to process")
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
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
    test_loader = create_dataloader(
        cfg.PG.TEST.START_TIME,
        cfg.PG.TEST.END_TIME,
        cfg.PG.TEST.FREQUENCY,
        cfg.PG.HORIZON,
        cfg.PG.TEST.BATCH_SIZE,
        shuffle=False,
        distributed=args.dist,
    )

    aux_constants = utils_data.loadAllConstants(device=device)

    # Output collection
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

        timestamp = periods[1][0]
        forecast_list.append(forecast_np)
        target_list.append(target_np)
        timestamp_list.append(np.datetime64(datetime.strptime(timestamp, "%Y%m%d%H")))

        loss = calculate_loss(forecast, target_power, nn.L1Loss(), lsm_expanded)
        print(f"[RANK {rank}] Batch {batch_id} loss: {loss.item()}")
        loss_list.append(loss.item())

    # Gather or save only from rank 0
    if rank == 0:
        print(f"Loss over all batches: {np.mean(loss_list)}")

        forecast_arr = np.stack(forecast_list)
        target_arr = np.stack(target_list)
        time_arr = np.array(timestamp_list)

        lat = test_loader.dataset.era5_surface["latitude"].values
        lon = test_loader.dataset.era5_surface["longitude"].values

        ds = xr.Dataset(
            {
                "forecast": (["time", "lat", "lon"], forecast_arr),
                "target": (["time", "lat", "lon"], target_arr),
            },
            coords={"time": time_arr, "lat": lat, "lon": lon},
        )

        out_path = os.path.join(args.output_dir, "test_loss_function.zarr")
        ds.to_zarr(out_path, mode="w")
        print(f"Saved Zarr to {out_path}")
    else:
        print(f"[RANK {rank}] Finished without saving.")

    if args.dist:
        torch.distributed.barrier()

    print(f"[RANK {rank}] Inference complete.")
    if args.dist:
        destroy_process_group()