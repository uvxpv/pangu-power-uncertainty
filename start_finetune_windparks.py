"""
Main entry point for fine-tuning Pangu-Weather models on real wind park data.

This script fine-tunes Pangu-Weather-based models using parameter-efficient fine-tuning
on real wind farm power generation data (windpark_dataset.py). Unlike the synthetic dataset training script,
this script works with actual wind park observations and measurements.

The script supports both single-GPU and distributed multi-GPU training modes.

Usage:
    # Single GPU training
    python start_finetune_windparks.py --type_net north_sea_conv_lora

    # Distributed training on 4 GPUs
    torchrun --nproc_per_node=4 start_finetune_windparks.py --dist --type_net north_sea_conv_lora

Arguments:
    --type_net: Network type identifier for saving results (default: "north_sea_conv_lora")
    --dist: Enable distributed training mode
    --start_epoch: Starting epoch for training/resuming (default: 1)
"""

import argparse
from pangu_power.finetune.finetune_windparks import main_windpark
from pangu_power.finetune.finetune_power import ddp_setup


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune Pangu model on real wind park data"
    )
    parser.add_argument(
        "--type_net",
        type=str,
        default="north_sea_conv_lora",
        help="Network type identifier for saving results",
    )
    parser.add_argument(
        "--dist", action="store_true", help="Enable distributed training mode"
    )
    parser.add_argument(
        "--start_epoch",
        type=int,
        default=1,
        help="Starting epoch for training (use > 1 to resume)",  # might be obsolete, if epoch is saved in the model checkpoint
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

    print(f"World size: {world_size if args.dist else 1}")

    # Run main training function
    main_windpark(rank, args, local_rank, world_size)

    print(f"Training complete!")
