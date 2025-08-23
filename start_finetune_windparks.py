import argparse
from pangu_power.finetune.finetune_windparks import main_windpark
from pangu_power.finetune.finetune_power import ddp_setup


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Pangu model on real wind park data")
    parser.add_argument(
        "--type_net", 
        type=str, 
        default="north_sea_conv_lora",
        help="Network type identifier for saving results"
    )
    parser.add_argument(
        "--dist", 
        action="store_true", 
        help="Enable distributed training mode"
    )
    parser.add_argument(
        "--start_epoch", 
        type=int, 
        default=1, 
        help="Starting epoch for training (use > 1 to resume)"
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
