import argparse
import math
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
from perlin_numpy import generate_perlin_noise_2d
from uncertainty_approaches.gaussian_pertubation.gaussian_pertubation import load_mean_stds

def perlin_noise_perturbation(input_upper: torch.Tensor, input_surface: torch.Tensor, noise_scale: float = 0.01, stds_upper: torch.Tensor = None, stds_surface: torch.Tensor = None) -> tuple:
    """
    ! Only works for batch size 1 currently
    Adds 2D Perlin noise (3 octaves) to upper and surface level input tensors.

    Per-octave parameters (from the referenced method):
        - weights: [0.2, 0.1, 0.05]
        - periods per axis (res): [(12, 12), (24, 24), (48, 48)]

    The resulting combined field is broadcast across variables/levels and scaled by
    each variable's spatial standard deviation and the provided noise_scale.

    Args:
        input_upper (torch.Tensor): Tensor of shape (1, 5, 13, H, W)
        input_surface (torch.Tensor): Tensor of shape (1, 4, H, W)
        noise_scale (float): Global scale factor applied to the combined Perlin field
        mean_stds_path (str): Path to zarr file with pre-calculated mean standard deviations

    Returns:
        tuple: Perturbed tensors of same shape as inputs
    """
    assert input_upper.dim() == 5 and input_upper.shape[0] == 1
    assert input_surface.dim() == 4 and input_surface.shape[0] == 1

    device = input_upper.device

    if stds_upper is not None and stds_surface is not None:
        # Use pre-calculated mean standard deviations
        stds_upper = stds_upper.to(device)
        stds_surface = stds_surface.to(device)
    else:
        # Original behavior: compute stds for each variable (across spatial dimensions)
        stds_upper = input_upper.view(1, 5, 13, -1).std(dim=3, keepdim=True).view(1, 5, 13, 1, 1)
        stds_surface = input_surface.view(1, 4, -1).std(dim=2, keepdim=True).view(1, 4, 1, 1)

    # Spatial dimensions
    H = input_surface.shape[-2]
    W = input_surface.shape[-1]

    # Helper: generate 3-octave Perlin field with specified weights/resolutions.
    # perlin-numpy requires shape to be a multiple of res for each octave; use 48 (lcm of 12,24,48).
    lcm_res = 48
    H_adj = math.ceil(H / lcm_res) * lcm_res  # 768 for H=721
    W_adj = math.ceil(W / lcm_res) * lcm_res  # 1440 for W=1440

    weights = [0.2, 0.1, 0.05]
    periods = [(12, 12), (24, 24), (48, 48)]

    combined = np.zeros((H_adj, W_adj), dtype=np.float32)
    for w, res in zip(weights, periods):
        perlin = generate_perlin_noise_2d((H_adj, W_adj), res, tileable=(False, True)).astype(np.float32) # only tileable at longitude, through periodicity
        combined += w * perlin

    # Resize to (H, W) by cropping 
    combined = combined[:H, :W]

    perlin_field = torch.from_numpy(combined).to(device=device, dtype=torch.float32)
    perlin_field = perlin_field.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (1,1,1,H,W)

    noise_upper = perlin_field * stds_upper * noise_scale
    noise_surface = perlin_field.squeeze(2) * stds_surface * noise_scale  # (1,1,H,W) broadcast to (1,4,1,1)

    perturbed_upper = input_upper + noise_upper
    perturbed_surface = input_surface + noise_surface

    return perturbed_upper.to(torch.float32), perturbed_surface.to(torch.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/real_data/lora_ups_r16_from_ups/models/best_model.pth", help="Path to saved model checkpoint")
    parser.add_argument("--output_dir", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/real_data", help="Directory to save outputs")
    parser.add_argument("--num_batches", type=int, default=5, help="Number of batches to process")
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    parser.add_argument("--ensemble_size", type=int, default=20, help="Number of ensemble members")
    parser.add_argument("--noise_scale", type=float, default=1.5, help="Scale of the noise (multiplied with per-variable std)")
    parser.add_argument("--mean_stds_path", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/uncertainty_approaches/gaussian_pertubation/mean_stds_2022_corrected.zarr", 
                       help="Path to zarr file with pre-calculated mean standard deviations. If not provided, uses per-sample stds.")
    args = parser.parse_args()
    time_start = time.time()
    already_initialized = False

    stds_upper, stds_surface = load_mean_stds(args.mean_stds_path)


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

    _, test_loader, _= create_windpark_dataloaders( # TODO: set the validation load to 2023. !We can't use the test loader because its not distributed
        rank, world_size, args.dist
    )
    lat = test_loader.dataset.era5_surface["latitude"].values
    lon = test_loader.dataset.era5_surface["longitude"].values
    lat = lat.astype(np.float32)
    lon = lon.astype(np.float32)

    # Rank 0 initializes output
    if rank == 0:
        out_path = os.path.join(
            args.output_dir,
            f"Perlin_{int(time.time())}_{args.noise_scale}.zarr",
        )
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
            perturbed_upper, perturbed_surface = perlin_noise_perturbation(
                input_upper.clone(), input_surface.clone(), noise_scale=args.noise_scale, stds_upper=stds_upper, stds_surface=stds_surface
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
