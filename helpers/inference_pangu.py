from pangu_power.models.train_power import save_output_pth, model_inference_pangu
from pangu_power.era5_data import utils_data, utils
from pangu_power.finetune.finetune_power import create_dataloader, ddp_setup
from pangu_power.finetune.finetune_windparks import create_windpark_dataloaders
from pangu_power.models.pangu_model import PanguModel
from torch.nn.parallel import DistributedDataParallel as DDP
import argparse
import torch
from pangu_power.era5_data.config import cfg
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu_outputs",
        help="Directory to save pangu outputs",
    )
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    parser.add_argument("--use_real_data", action="store_true", help="Use real data")
    parser.add_argument(
        "--start_time",
        type=str,
        default=cfg.PG.TEST.START_TIME,
        help="Start date for dataset (YYYYMMDD)",
    )
    parser.add_argument(
        "--end_time",
        type=str,
        default=cfg.PG.TEST.END_TIME,
        help="End date for dataset (YYYYMMDD)",
    )
    parser.add_argument(
        "--frequency",
        type=str,
        default=cfg.PG.TEST.FREQUENCY,
        help="Sampling frequency (e.g., '6h', '12h', '24h')",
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
    aux_constants = utils_data.loadAllConstants(device=device)
    model_path = cfg.PG.BENCHMARK.PRETRAIN_24_torch

    # Load pretrained Pangu backbone
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = PanguModel(device=device).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    if args.dist:
        model = DDP(model, device_ids=[local_rank])

    # Ensure output directory exists (rank 0)
    if rank == 0:
        if not os.path.exists(args.output_dir):
            utils.mkdirs(args.output_dir)
    if args.dist:
        torch.distributed.barrier()

    with torch.no_grad():
        if args.use_real_data:
            _train_loader, val_loader, _test_loader = create_windpark_dataloaders(
                rank=rank,
                world_size=world_size,
                distributed=args.dist,
            )
            dataloader = val_loader
        else:
            dataloader = create_dataloader(
                args.start_time,
                args.end_time,
                args.frequency,
                cfg.PG.HORIZON,
                cfg.PG.TEST.BATCH_SIZE,
                shuffle=False,
                distributed=args.dist,
            )
        if rank == 0:
            print(f"Starting inference over daily samples...")

        for batch_idx, batch in enumerate(dataloader):
            if args.use_real_data:
                (
                    input_upper,
                    input_surface,
                    _input_power,
                    _target_power,
                    _target_upper,
                    _target_surface,
                    periods,
                    _input_mask,
                    _target_mask,
                ) = batch
            else:
                (
                    input_upper,
                    input_surface,
                    _input_power,
                    _target_power,
                    _target_upper,
                    _target_surface,
                    periods,
                ) = batch

            input_upper = input_upper.to(device)
            input_surface = input_surface.to(device)

            # Run Pangu inference (no LSM masking applied)
            output_upper, output_surface = model_inference_pangu(
                model, input_upper, input_surface, aux_constants
            )

            # Extract target timestamp (YYYYMMDDHH)
            target_time = periods[1][0]

            # Save outputs
            save_output_pth(
                output_upper.squeeze().cpu(),
                output_surface.squeeze().cpu(),
                target_time,
                args.output_dir,
            )

            if rank == 0 and (batch_idx + 1) % 50 == 0:
                print(f"Processed {batch_idx + 1} samples")

        if rank == 0:
            print(f"Completed.")

    if args.dist:
        torch.distributed.barrier()
        from torch.distributed import destroy_process_group

        destroy_process_group()


if __name__ == "__main__":
    main()
