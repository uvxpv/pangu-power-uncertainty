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

def random_noise_perturbation(input_upper: torch.Tensor, input_surface: torch.Tensor, noise_scale: float = 0.01) -> tuple:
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


#All on GPU Version!!! runs out of memory fore >7 members on mi300 and >5 on mi250
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/fformula2-lora/24/models/best_model.pth", help="Path to saved model checkpoint")
    parser.add_argument("--output_dir", type=str, default="./ensemble_forecast_output", help="Directory to save outputs")
    parser.add_argument("--num_batches", type=int, default=15, help="Number of batches to process")
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    parser.add_argument("--ensemble_size", type=int, default=8, help="Number of ensemble members")
    parser.add_argument("--noise_scale", type=float, default=0.2, help="Scale of the noise (multiplied with per-variable std)")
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

    for batch_id, batch in enumerate(test_loader):
        if batch_id >= args.num_batches:
            break

        # move inputs to GPU once
        input_upper, input_surface, _, target_power, _, _, periods = batch
        input_upper   = input_upper.to(device)
        input_surface = input_surface.to(device)
        target_power  = target_power.to(device)  # [1, lat, lon]
        target_tensor = target_power.squeeze(0).unsqueeze(0)  

        # 1) build lists of GPU tensors
        local_forecasts = []
        local_losses    = []
        for m in range(args.ensemble_size):
            pu, ps = random_noise_perturbation(
                input_upper.clone(),
                input_surface.clone(),
                noise_scale=args.noise_scale
            )
            f = model_inference_power(model, pu, ps, aux_constants)     # still GPU
            lsm = load_land_sea_mask(f.device)                          
            f = (f * lsm).squeeze(0)        # now shape [lat, lon] on GPU

            local_forecasts.append(f)       # collect on GPU
            local_losses.append(
                calculate_loss(f[None], target_power, nn.L1Loss(), lsm).item()
            )
            print(f"[RANK {rank}] Batch {batch_id} member {m} loss {local_losses[-1]:.4f}")

        # 2) stack into a single GPU tensor [E, lat, lon]
        forecast_tensor = torch.stack(local_forecasts, dim=0)  # dtype float32 on GPU        print("target_tensor.shape", target_tensor.shape)

        # 3) convert timestamp once to int64 on GPU
        timestamp_np   = np.datetime64(datetime.strptime(periods[1][0], "%Y%m%d%H"), "ns")
        timestamp_int  = int(timestamp_np.astype("datetime64[ns]").astype("int64"))
        timestamp_t    = torch.tensor(timestamp_int, device=device, dtype=torch.int64)

        # 4) prepare gather buffers (on GPU)
        gf = [torch.zeros_like(forecast_tensor) for _ in range(world_size)]
        gs = [torch.zeros_like(timestamp_t)     for _ in range(world_size)]
        gt = [torch.zeros_like(target_tensor)   for _ in range(world_size)]

        if args.dist:
            torch.distributed.barrier()
            torch.distributed.all_gather(gf, forecast_tensor)
            torch.distributed.all_gather(gs, timestamp_t)
            torch.distributed.all_gather(gt, target_tensor)

        # 5) only rank 0 moves to CPU/NumPy and writes Zarr
        if rank == 0:
            # concatenate forecasts into [world_size*E, lat, lon]
            all_fc = torch.cat(gf, dim=0).cpu().numpy()
            all_tgt = torch.cat(gt, dim=0).cpu().numpy()
            # recover time stamps
            all_times = [np.datetime64(int(s.cpu().item()), "ns") for s in gs]


            # loop over each sub-block (one per original rank)
            for idx, (fc_block, tgt_block, ts) in enumerate(zip(
                all_fc.reshape(world_size, args.ensemble_size, *all_fc.shape[1:]),
                all_tgt,
                all_times
            )):
                ds = xr.Dataset(
                    {
                    "forecast": (["ensemble","time","lat","lon"], fc_block),
                    "target":   (["time","lat","lon"],       tgt_block)
                    },
                    coords={
                    "ensemble": np.arange(args.ensemble_size),
                    "time":     [ts],
                    "lat":      lat,
                    "lon":      lon
                    }
                )

                if not already_initialized:
                    ds.to_zarr(out_path, mode="w") # we overwrite files if the same output directory is used
                    already_initialized = True
                else:
                    ds.to_zarr(out_path, mode="a", append_dim="time", consolidated=True)
            del all_fc, all_times, all_tgt
 
        # right after writing (or if rank != 0, right after gather):
        del forecast_tensor, timestamp_t
        del gf, gs
        torch.cuda.empty_cache()

        # also clear any Python references to the raw NumPy batch:
        del batch, input_upper, input_surface, target_power
        import gc; gc.collect()
        print(f"[RANK {rank}] Batch {batch_id} done.")
    # Done
    if rank == 0:
        print(f"Saved Zarr dataset to {out_path}")

    time_end = time.time()
    print(f"[RANK {rank}] Time taken: {time_end - time_start:.2f}s")
    if args.dist:
        destroy_process_group()
