"""
Finetune pangu_power on 18 wind parks from ENTSO-E data
Training on data up to 2018, validation on 2019, test on 2020
"""

import os
from argparse import Namespace
import torch
from torch.optim import AdamW
from torch.optim.adam import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data.distributed import DistributedSampler
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils import data
import logging
from ..finetune.finetune_power import setup_logger, load_model, setup_writer
from ..era5_data.config import cfg

from ..era5_data import utils
from ..era5_data.windpark_dataset import WindParkDataset
from ..models.train_power import train


def create_windpark_dataloaders(
    rank: int = 0,
    world_size: int = 1,
    distributed: bool = False,
) -> tuple:
    """
    Create data loaders for wind park training.

    Parameters
    ----------
    rank : int
        Process rank for distributed training
    world_size : int
        Total number of processes
    distributed : bool
        Whether to use distributed training

    Returns
    -------
    tuple
        (train_loader, val_loader, test_loader)
    """
    # Wind park data paths
    windpark_data_path = cfg.REAL_WINDPARKS.DATA_PATH
    era5_path = cfg.ERA5_PATH_21_22_23
    old_era5_path = cfg.ERA5_PATH

    # Create datasets with proper date splits
    train_dataset = WindParkDataset(
        filepath_era5=old_era5_path,
        filepath_windpark=windpark_data_path,
        startDate=cfg.REAL_WINDPARKS.TRAIN.START_TIME,
        endDate=cfg.REAL_WINDPARKS.TRAIN.END_TIME,
        freq=cfg.REAL_WINDPARKS.TRAIN.FREQUENCY,
        horizon=cfg.PG.HORIZON,
        seed=cfg.GLOBAL.SEED,
    )

    val_dataset = WindParkDataset(
        filepath_era5=era5_path,  # TODO: make it explicit which era5 path to use. For RFP we need the old one because of the past states
        filepath_windpark=windpark_data_path,
        startDate=cfg.REAL_WINDPARKS.VAL.START_TIME,
        endDate=cfg.REAL_WINDPARKS.VAL.END_TIME,
        freq=cfg.REAL_WINDPARKS.VAL.FREQUENCY,  # Less frequent for validation
        horizon=cfg.PG.HORIZON,
        seed=cfg.GLOBAL.SEED,
    )

    test_dataset = WindParkDataset(
        filepath_era5=era5_path,
        filepath_windpark=windpark_data_path,
        startDate=cfg.REAL_WINDPARKS.TEST.START_TIME,
        endDate=cfg.REAL_WINDPARKS.TEST.END_TIME,
        freq=cfg.REAL_WINDPARKS.TEST.FREQUENCY,
        horizon=cfg.PG.HORIZON,
        seed=cfg.GLOBAL.SEED,
    )

    # Create samplers for distributed training if needed
    if distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
        shuffle_train = False
        # TODO: change back to False for shuffle
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
    else:  # TODO: parallelize test
        train_sampler = None
        val_sampler = None
        test_sampler = None
        shuffle_train = True

    # Create data loaders
    train_loader = data.DataLoader(
        train_dataset,
        batch_size=cfg.PG.TRAIN.BATCH_SIZE,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = data.DataLoader(
        val_dataset,
        batch_size=cfg.PG.VAL.BATCH_SIZE,
        shuffle=False,
        sampler=val_sampler,
        num_workers=0,
        pin_memory=True,
    )

    test_loader = data.DataLoader(
        test_dataset,
        batch_size=cfg.PG.TEST.BATCH_SIZE,
        shuffle=False,
        # sampler=test_sampler,
        num_workers=0,
        pin_memory=True,
    )

    if rank == 0:
        print(f"Created wind park data loaders:")
        print(f"  Train: {len(train_dataset)} samples")
        print(f"  Val: {len(val_dataset)} samples")
        print(f"  Test: {len(test_dataset)} samples")

    return train_loader, val_loader, test_loader


def main_windpark(
    rank: int,
    args: Namespace,
    local_rank: int,
    world_size: int,
) -> None:
    """
    Main training function for wind park fine-tuning.

    Parameters
    ----------
    rank : int
        Process rank
    args : Namespace
        Command line arguments
    local_rank : int
        Local GPU rank
    world_size : int
        Total number of processes
    """
    # Setup distributed training if enabled
    distributed = args.dist if hasattr(args, "dist") else False

    # Create result directory
    res_path = os.path.join(cfg.PG_OUT_PATH, "real_data", args.type_net)

    if rank == 0:
        utils.mkdirs(res_path)
        writer = setup_writer(res_path)
        logger = setup_logger(args.type_net, cfg.PG.HORIZON, res_path)
        logger.info(f"Start finetuning {args.type_net} on energy dataset")
    else:
        writer = None
        logger = None

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # Create data loaders
    train_loader, val_loader, test_loader = create_windpark_dataloaders(
        rank, world_size, distributed
    )
    if rank == 0:
        print(f"Train loader: {len(train_loader)}")

    # Load model
    model = load_model(device)

    if distributed:
        model = DDP(model, device_ids=[local_rank])

    # If static graph is not set, LoRA returns errors.
    if cfg.POWER.LORA:
        model._set_static_graph()

    # Setup optimizer and scheduler
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        weight_decay=1e-5,
        lr=5e-4,  # 1e-5 to5e-5
        betas=(0.9, 0.999),
    )

    if rank == 0:
        msg = "\n"
        msg += utils.torch_summarize(model, show_weights=False)
        logger.info(msg)

    # Print test name again after model summary (it is very long)
    if rank == 0:
        logger.info(f"Start finetuning {args.type_net} on energy dataset")

    torch.set_num_threads(cfg.GLOBAL.NUM_THREADS)

    lr_scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6, verbose=True
    )

    start_epoch = args.start_epoch

    resumed = False

    if cfg.POWER.USE_CHECKPOINT:
        # TODO: check this again as https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
        # says one should load the scheduler first
        checkpoint = torch.load(cfg.POWER.CHECKPOINT, map_location=device)
        if isinstance(checkpoint, dict) and all(
            k in checkpoint for k in ("optimizer", "lr_scheduler")
        ):
            try:
                optimizer.load_state_dict(checkpoint["optimizer"])
                resumed = True
            except Exception as e:
                if rank == 0:
                    logger.warning(
                        f"Optimizer state not loaded ({e.__class__.__name__}); "
                        "likely different trainable params. Using fresh optimizer."
                    )
            # only try scheduler if optimizer loaded (keeps them in sync)
            if resumed:
                try:
                    lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
                except Exception as e:
                    resumed = False
                    if rank == 0:
                        logger.warning(
                            f"LR scheduler state not loaded ({e.__class__.__name__}); "
                            "using fresh scheduler."
                        )
                if "epoch" in checkpoint:
                    start_epoch = checkpoint["epoch"] + 1

    # Train the model
    model = train(
        model,
        train_loader,
        val_loader,
        optimizer,
        lr_scheduler,
        res_path,
        writer,
        logger,
        start_epoch,
        rank,
        device,
        use_windpark_mask=True,  # Enable wind park masking
    )

    # Test the best model
    if rank == 0:
        logger.info("Training complete. Testing best model...")
        test_windpark(test_loader, logger, device, args)

    # Cleanup
    if distributed:
        destroy_process_group()

    if rank == 0:
        writer.close()


def test_windpark(
    test_loader: data.DataLoader,
    logger: logging.Logger,
    device: torch.device,
    args: Namespace,
) -> None:
    """
    Test the model on wind park test data.

    Parameters
    ----------
    model : nn.Module
        The trained model
    test_loader : data.DataLoader
        Test data loader
    res_path : str
        Path to save results
    logger : logging.Logger
        Logger for output
    device : torch.device
        Device to run on
    """
    from ..models.test_power import test

    output_path = os.path.join(cfg.PG_OUT_PATH, "real_data", args.type_net)
    utils.mkdirs(output_path)
    logger = setup_logger(args.type_net.split("/")[-1], cfg.PG.HORIZON, output_path)
    logger.info(f"Begin testing: {args.type_net}")

    best_model = torch.load(
        os.path.join(output_path, "models/best_model.pth"),
        map_location=device,
        weights_only=False,
    ).to(device)

    # Run testing with wind park masking - note the parameter order
    test(
        test_loader,
        best_model,
        device,
        output_path,
        logger,
        use_windpark_mask=True,
    )

    logger.info("Wind park testing complete")
