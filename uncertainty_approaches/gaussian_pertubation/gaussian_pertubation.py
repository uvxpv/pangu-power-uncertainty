import argparse
import os
import torch
from pangu_power.era5_data import utils, utils_data
from pangu_power.era5_data.config import cfg
from pangu_power.finetune.finetune_power import create_dataloader, ddp_setup
from pangu_power.models.train_power import model_inference_power, calculate_loss, load_land_sea_mask
import xarray as xr
import numpy as np
from datetime import datetime
import torch.nn as nn
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import time
from pangu_power.finetune.finetune_windparks import create_windpark_dataloaders

def load_mean_stds(zarr_path: str) -> tuple:
    """
    Load pre-calculated mean standard deviations from zarr file.
    
    Args:
        zarr_path (str): Path to the zarr file containing mean standard deviations
        
    Returns:
        tuple: (upper_stds, surface_stds) as tensors ready for broadcasting
    """
    ds = xr.open_zarr(zarr_path)

    # reverse the order of pressure levels
    upper_stds = ds['upper_std'].values[:, ::-1].copy()
    surface_stds = ds['surface_std'].values
    
    # Load the standard deviations
    upper_stds = torch.from_numpy(upper_stds).float()  # Shape: (5, 13)
    surface_stds = torch.from_numpy(surface_stds).float()  # Shape: (4,)

    
    # Reshape for broadcasting with input tensors
    # upper_stds: (5, 13) -> (1, 5, 13, 1, 1) for broadcasting with (batch, 5, 13, H, W)
    # surface_stds: (4,) -> (1, 4, 1, 1) for broadcasting with (batch, 4, H, W)
    upper_stds = upper_stds.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # (1, 5, 13, 1, 1)
    surface_stds = surface_stds.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # (1, 4, 1, 1)
    
    return upper_stds, surface_stds

def random_noise_perturbation(input_upper: torch.Tensor, input_surface: torch.Tensor, 
                            noise_scale: float = 0.01, 
                            mean_stds_path: str = None) -> tuple:
    """
    ! Only works for batch size 1 currently
    Adds Gaussian noise to upper and surface level input tensors, preserving batch dimension.

    Args:
        input_upper (torch.Tensor): Tensor of shape (1, 5, 13, H, W)
        input_surface (torch.Tensor): Tensor of shape (1, 4, H, W)
        noise_scale (float): Scale of the noise (multiplied with per-variable std)
        mean_stds_path (str): Path to zarr file with pre-calculated mean standard deviations.
                             If None, calculates per-sample stds (original behavior).

    Returns:
        tuple: Perturbed tensors of same shape as inputs
    """
    assert input_upper.dim() == 5 and input_upper.shape[0] == 1
    assert input_surface.dim() == 4 and input_surface.shape[0] == 1

    device = input_upper.device

    if mean_stds_path is not None:
        # Use pre-calculated mean standard deviations
        stds_upper, stds_surface = load_mean_stds(mean_stds_path)
        stds_upper = stds_upper.to(device)
        stds_surface = stds_surface.to(device)
    else:
        # Original behavior: compute stds for each variable (across spatial dimensions)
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
    parser.add_argument("--model_path", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/real_data/lora_ups_r16_from_ups/models/best_model.pth", help="Path to saved model checkpoint")
    parser.add_argument("--output_dir", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/real_data", help="Directory to save outputs")
    parser.add_argument("--num_batches", type=int, default=5, help="Number of batches to process")
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    parser.add_argument("--ensemble_size", type=int, default=10, help="Number of ensemble members")
    parser.add_argument("--noise_scale", type=float, default=0.5, help="Scale of the noise (multiplied with per-variable std)")
    parser.add_argument("--mean_stds_path", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/uncertainty_approaches/gaussian_pertubation/mean_stds_2022_corrected.zarr", 
                       help="Path to zarr file with pre-calculated mean standard deviations. If not provided, uses per-sample stds.")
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
        
        # Log which standard deviation approach is being used
        if args.mean_stds_path is not None:
            print(f"Using pre-calculated mean standard deviations from: {args.mean_stds_path}")
            if not os.path.exists(args.mean_stds_path):
                print(f"ERROR: Mean stds file not found at {args.mean_stds_path}")
                exit(1)
        else:
            print("Using per-sample standard deviations (original approach)")

    # Sync before all processes start
    if args.dist:
        torch.distributed.barrier()
    # Load data + constants
    # 2021-12-21 2021-12-22 ... 2022-12-18 -> currently the testset for the easyuq method
    # test_loader = create_dataloader(
    #     '20211220',
    #     # cfg.PG.TEST.START_TIME,
    #     '20221218',
    #     #cfg.PG.TEST.END_TIME,
    #     cfg.PG.TEST.FREQUENCY,
    #     cfg.PG.HORIZON,
    #     1, #cfg.PG.TEST.BATCH_SIZE,
    #     shuffle=False,
    #     distributed=args.dist,
    # )
    _, test_loader, _= create_windpark_dataloaders( # TODO: set the validation load to 2023. !We can't use the test loader because its not distributed
        rank, world_size, args.dist
    )
    lat = test_loader.dataset.era5_surface["latitude"].values
    lon = test_loader.dataset.era5_surface["longitude"].values
    lat = lat.astype(np.float32)
    lon = lon.astype(np.float32)

    # Rank 0 initializes output
    if rank == 0:
        out_path = os.path.join(args.output_dir, f"Gaussian_{int(time.time())}_{args.noise_scale}.zarr")
        if os.path.exists(out_path):
            print(f"Removing previous output at {out_path}")
            import shutil
            shutil.rmtree(out_path)

    aux_constants = utils_data.loadAllConstants(device=device)
    # Load land-sea mask once on the correct device
    lsm_expanded = load_land_sea_mask(device)
    for batch_id, batch in enumerate(test_loader):
        if batch_id >= args.num_batches:
            break

        # Windpark dataset returns masks as last two elements
        # (input_upper, input_surface, input_power, target_power, target_upper, target_surface, periods, input_mask, target_mask)
        if len(batch) == 9:
            (
                input_upper,
                input_surface,
                _input_power,
                target_power,
                _target_upper,
                _target_surface,
                periods,
                _input_mask,
                target_mask,
            ) = batch
        else:
            (
                input_upper,
                input_surface,
                _input_power,
                target_power,
                _target_upper,
                _target_surface,
                periods,
            ) = batch
            target_mask = None

        input_upper = input_upper.to(device)
        input_surface = input_surface.to(device)
        target_power = target_power.to(device)
        if target_mask is not None:
            target_mask = target_mask.to(device)

        forecast_batch = []

        for m in range(args.ensemble_size):
            perturbed_upper, perturbed_surface = random_noise_perturbation(
                input_upper.clone(), input_surface.clone(), 
                noise_scale=args.noise_scale,
                mean_stds_path=args.mean_stds_path
            )

            forecast = model_inference_power(model, perturbed_upper, perturbed_surface, aux_constants)

            forecast_np = forecast.squeeze().detach().cpu().numpy()
            forecast_batch.append(forecast_np)



            print(f"[RANK {rank}] Batch {batch_id} ensemble {m} done")

        target_np = target_power.squeeze().detach().cpu().numpy()
        timestamp = periods[1][0]
        timestamp_np = np.datetime64(datetime.strptime(timestamp, "%Y%m%d%H"), 'ns')
        timestamp_int = timestamp_np.astype('datetime64[ns]').astype('int64')
        timestamp_tensor = torch.tensor(timestamp_int, dtype=torch.int64, device=device)

        forecast_tensor = torch.stack(
            [torch.from_numpy(f).to(device) for f in forecast_batch], dim=0
        )    
        target_tensor = torch.from_numpy(target_np).to(device)

        if args.dist:
            gathered_forecasts = [torch.zeros_like(forecast_tensor) for _ in range(world_size)]
            gathered_targets = [torch.zeros_like(target_tensor) for _ in range(world_size)]
            gathered_timestamps = [torch.zeros_like(timestamp_tensor) for _ in range(world_size)]

            # Sync
            torch.distributed.barrier()

            torch.distributed.all_gather(gathered_forecasts, forecast_tensor)
            torch.distributed.all_gather(gathered_targets, target_tensor)
            torch.distributed.all_gather(gathered_timestamps, timestamp_tensor)
        else:
            gathered_forecasts = [forecast_tensor]
            gathered_targets = [target_tensor]
            gathered_timestamps = [timestamp_tensor]

        # ToDo: only saves on rank 0 currently without merging results
        # Only rank 0 writes
        if rank == 0:
            for i in range(world_size):
                forecast_batch = gathered_forecasts[i].cpu().numpy()
                target_np = gathered_targets[i].cpu().numpy()
                ts = np.datetime64(int(gathered_timestamps[i].cpu().item()), 'ns')

                batch_ds = xr.Dataset(
                    {
                        "forecast": (["ensemble", "time", "lat", "lon"],
                                    np.expand_dims(np.array(forecast_batch), axis=1)),
                        "target": (["time", "lat", "lon"],
                                np.expand_dims(target_np, axis=0)),
                    },
                    coords={
                        "ensemble": np.arange(args.ensemble_size),
                        "time": np.array([ts]),
                        "lat": lat,
                        "lon": lon,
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
