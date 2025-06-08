import torch
import argparse
from pangu_power.finetune.finetune_power import main, test_best_model, ddp_setup

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--type_net", type=str, default="fformula2-mi250")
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
    main(rank, args, world_size, local_rank)

    # Test the best model on the test dataset
    if rank == 0:
        torch.cuda.empty_cache()
        test_best_model(args, local_rank)

    # # Baseline tests (run separately)
    # if rank == 0:
    #     test_baselines(args, local_rank, 'formula')
