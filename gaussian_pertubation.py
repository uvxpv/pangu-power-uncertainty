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
import time
from torch.distributed import all_gather_object

def random_noise_perturbation(input_upper: torch.Tensor, input_surface: torch.Tensor, noise_scale: float = 0.001) -> tuple:
    """
    ! Only works for batch size 1 currently
    Adds Gaussian noise to upper and surface level input tensors, preserving batch dimension.

    Args:
        input_upper (torch.Tensor): Tensor of shape (1, 5, 13, H, W)
        input_surface (torch.Tensor): Tensor of shape (1, 4, H, W)
        noise_scale (float): Scale of the noise (multiplied with per-variable std)

    Returns:
        tuple: Perturbed tensors of same shape as inputs
    """
    assert input_upper.dim() == 5 and input_upper.shape[0] == 1
    assert input_surface.dim() == 4 and input_surface.shape[0] == 1

    device = input_upper.device

    # Compute stds for each variable (across spatial dimensions)
    stds_upper = input_upper.view(1, 5, 13, -1).std(dim=3, keepdim=True).view(1, 5, 13, 1, 1)
    stds_surface = input_surface.view(1, 4, -1).std(dim=2, keepdim=True).view(1, 4, 1, 1)

    # Apply noise
    noise_upper = torch.randn_like(input_upper) * stds_upper * noise_scale
    noise_surface = torch.randn_like(input_surface) * stds_surface * noise_scale

    perturbed_upper = input_upper + noise_upper
    perturbed_surface = input_surface + noise_surface

    return perturbed_upper.to(torch.float32), perturbed_surface.to(torch.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/fformula2-lora/24/models/best_model.pth", help="Path to saved model checkpoint")
    parser.add_argument("--output_dir", type=str, default="./ensemble_forecast_output", help="Directory to save outputs")
    parser.add_argument("--num_batches", type=int, default=1, help="Number of batches to process")
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    parser.add_argument("--ensemble_size", type=int, default=4, help="Number of ensemble members")
    args = parser.parse_args()
    time_start = time.time()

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
    # 2021-12-21 2021-12-22 ... 2022-12-18 -> currently the testset for the easyuq method
    test_loader = create_dataloader(
        '20211220',
        # cfg.PG.TEST.START_TIME,
        '20221218',
        #cfg.PG.TEST.END_TIME,
        cfg.PG.TEST.FREQUENCY,
        cfg.PG.HORIZON,
        1, #cfg.PG.TEST.BATCH_SIZE,
        shuffle=False,
        distributed=args.dist,
    )
    lat = test_loader.dataset.era5_surface["latitude"].values
    lon = test_loader.dataset.era5_surface["longitude"].values
    num_lat, num_lon = len(lat), len(lon)
    print(f"Number of batches: {len(test_loader)}")

    # Rank 0 initializes output
    if rank == 0:
        out_path = os.path.join(args.output_dir, "Ensemble_Forecast.zarr")
        if os.path.exists(out_path):
            os.remove(out_path)
            print(f"Removed existing output file at {out_path}")
        print(f"Saving to {out_path}")

    aux_constants = utils_data.loadAllConstants(device=device)

    # Output collection
    forecast_array = np.empty((args.ensemble_size, args.num_batches, num_lat, num_lon), dtype=np.float32)
    target_array = np.empty((args.num_batches, num_lat, num_lon), dtype=np.float32)
    timestamp_array = np.empty((args.num_batches,), dtype="datetime64[ns]")
    loss_array = np.empty((args.ensemble_size, args.num_batches), dtype=np.float32)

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


        for m in range(args.ensemble_size):
            perturbed_upper, perturbed_surface = random_noise_perturbation(
                input_upper.clone(), input_surface.clone(), noise_scale=0.001
            )

            forecast = model_inference_power(model, perturbed_upper, perturbed_surface, aux_constants)
            lsm_expanded = load_land_sea_mask(forecast.device)
            forecast = forecast * lsm_expanded

            forecast_array[m, batch_id] = forecast.squeeze().detach().cpu().numpy()
            loss_array[m, batch_id] = calculate_loss(forecast, target_power, nn.L1Loss(), lsm_expanded).item()
            print(f"[RANK {rank}] Batch {batch_id} ensemble {m} done. Loss: {loss_array[m, batch_id]}")


        target_array[batch_id] = target_power.squeeze().detach().cpu().numpy()
        timestamp = periods[1][0]
        timestamp_array[batch_id] = np.datetime64(datetime.strptime(timestamp, "%Y%m%d%H"))



    # Convert to list for all_gather_object
    forecast_list = [forecast_array[m].tolist() for m in range(args.ensemble_size)]
    target_list = target_array.tolist()
    timestamp_list = timestamp_array.tolist()
    loss_list = [loss_array[m].tolist() for m in range(args.ensemble_size)]
    
    # Sync before saving
    if args.dist:
        torch.distributed.barrier()

    # Collect results from all ranks
    if args.dist:
        all_forecast_lists = [None for _ in range(world_size)]
        all_target_lists = [None for _ in range(world_size)]
        all_timestamp_lists = [None for _ in range(world_size)]
        all_loss_lists = [None for _ in range(world_size)]

        all_gather_object(all_forecast_lists, forecast_list)
        all_gather_object(all_target_lists, target_list)
        all_gather_object(all_timestamp_lists, timestamp_list)
        all_gather_object(all_loss_lists, loss_list)

        if rank == 0:
            # Flatten nested results
            forecast_list = [sum(member_lists, []) for member_lists in zip(*all_forecast_lists)]
            target_list = sum(all_target_lists, [])
            timestamp_list = sum(all_timestamp_lists, [])
            loss_list = [sum(m, []) for m in zip(*all_loss_lists)]

    # Save only on rank 0
    if rank == 0:
        print(f"Loss per ensemble (mean over batches):")
        for m in range(args.ensemble_size):
            print(f"  Member {m}: {np.mean(loss_list[m])}")

        forecast_ens_arr = np.array(forecast_list, dtype=np.float32)  # shape: [ensemble, T, lat, lon]
        target_arr = np.array(target_list, dtype=np.float32)
        time_arr = np.array([np.datetime64(ts, 'ns') for ts in timestamp_list])
        print(time_arr)

        lat = test_loader.dataset.era5_surface["latitude"].values
        lon = test_loader.dataset.era5_surface["longitude"].values

        ds = xr.Dataset(
            {
                "forecast": (["ensemble", "time", "lat", "lon"], forecast_ens_arr),
                "target": (["time", "lat", "lon"], target_arr),
            },
            coords={"ensemble": np.arange(args.ensemble_size), "time": time_arr, "lat": lat, "lon": lon},
        )

        out_path = os.path.join(args.output_dir, "Ensemble_Forecast.zarr")
        ds.to_zarr(out_path, mode="w")
        print(f"Saved Zarr to {out_path}")
    else:
        print(f"[RANK {rank}] Finished without saving.")

    time_end = time.time()
    print(f"Time taken: {time_end - time_start} seconds")

    print(f"[RANK {rank}] Inference complete.")
    if args.dist:
        destroy_process_group()