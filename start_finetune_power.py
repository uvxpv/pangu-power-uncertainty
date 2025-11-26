"""
Main entry point for fine-tuning Pangu-Weather models on synthetic power generation datasets.

This script fine-tunes Pangu-Weather-based models using parameter-efficient fine-tuning (LoRA)
on synthetic power generation data (energy_dataset.py). After training completes, it automatically evaluates
the best model on the test dataset.

The script supports both single-GPU and distributed multi-GPU training modes.

Usage:
    # Single GPU training
    python start_finetune_power.py --type_net fformula2

    # Distributed training on 4 GPUs
    torchrun --nproc_per_node=4 start_finetune_power.py --dist --type_net fformula2

Arguments:
    --type_net: Network type identifier for saving results (default: "fformula2")
    --dist: Enable distributed training mode
    --start_epoch: Starting epoch for training (default: 1)

After training, the best model checkpoint is automatically tested on the test dataset.
"""

import torch
import argparse
from pangu_power.finetune.finetune_power import main, test_best_model, ddp_setup

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--type_net", type=str, default="fformula2")
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    parser.add_argument(
        "--start_epoch", type=int, default=1, help="Starting epoch for training"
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
    main(rank, args, local_rank)

    # Test the best model on the test dataset
    if rank == 0:
        torch.cuda.empty_cache()
        test_best_model(args, local_rank)

    # # Baseline tests (run separately)
    # if rank == 0:
    #     test_baselines(args, local_rank, 'formula')
