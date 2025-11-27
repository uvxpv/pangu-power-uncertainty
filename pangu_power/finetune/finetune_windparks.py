"""
Fine-tuning module for Pangu-Weather models on real wind park generation data.

This module handles training and evaluation on sparse wind park datasets with
dynamic masking to exclude wind parks with missing data (NaN) at specific time steps.
Uses WindParkDataset which maps sparse wind park locations to the ERA5 grid.
"""

import os
from argparse import Namespace
import torch
from torch.optim import AdamW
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


def create_single_windpark_dataloader(
    start_date: str,
    end_date: str,
    batch_size: int = 1,
    freq: str = "24h",
    shuffle: bool = False,
    # Distributed params
    rank: int = 0,
    world_size: int = 1,
    distributed: bool = True,
    use_new_era5_path: bool = True,
    # Loader params
    num_workers: int = 0,  # currently only works for 0, because of .zarr in dataset
    pin_memory: bool = True,
) -> data.DataLoader:
    """
    Creates a single WindPark DataLoader with explicit control over date ranges and parameters.

    This function decouples the specific TRAIN/VAL/TEST config structure from the
    dataset creation, allowing for arbitrary time-splits and batch sizes.
    """

    # Resolve Paths (Use provided args, or fall back to Config)
    windpark_path = cfg.REAL_WINDPARKS.DATA_PATH
    era5_path = cfg.ERA5_PATH_21_22_23 if use_new_era5_path else cfg.ERA5_PATH

    # Instantiate Dataset
    dataset = WindParkDataset(
        filepath_era5=era5_path,
        filepath_windpark=windpark_path,
        startDate=start_date,
        endDate=end_date,
        freq=freq,
        horizon=cfg.PG.HORIZON,
        seed=cfg.GLOBAL.SEED,
    )

    # Handle Sampler
    sampler = None
    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,  # In distributed mode, sampler handles shuffling
            drop_last=True,
        )
        # If using DistributedSampler, loader shuffle must be False
        loader_shuffle = False
    else:
        loader_shuffle = shuffle

    # Create DataLoader
    loader = data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=loader_shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # Optional logging for this specific loader
    if rank == 0:
        print(
            f"Created Loader | Range: {start_date} to {end_date} | Samples: {len(dataset)}"
        )

    return loader


def create_windpark_dataloaders(
    rank: int = 0,
    world_size: int = 1,
    distributed: bool = False,
    use_new_era5_path: bool = True,
) -> tuple:
    """
    Create train/val/test DataLoaders for wind park fine-tuning.

    Instantiates WindParkDataset for each split and creates DataLoaders with
    optional distributed sampling. ERA5 data path is selected based on `new_era5_path`.

    Parameters
    ----------
    rank : int, optional
        Process rank for distributed training. Default is 0.
    world_size : int, optional
        Total number of processes. Default is 1.
    distributed : bool, optional
        If True, uses DistributedSampler for multi-GPU training. Default is False.
    new_era5_path : bool, optional
        If True, uses ERA5_PATH_21_22_23, else uses ERA5_PATH. Default is True.

    Returns
    -------
    tuple
        (train_loader, val_loader, test_loader) - Configured DataLoaders with
        batch sizes and sampling from config. All use pin_memory=True, num_workers=0.
    """
    # Wind park data paths
    windpark_data_path = cfg.REAL_WINDPARKS.DATA_PATH
    if use_new_era5_path:
        era5_path = cfg.ERA5_PATH_21_22_23  # ranges from 2021-2023
    else:
        era5_path = cfg.ERA5_PATH  # ranges from 1959-01-01 to 2023-01-09

    # Create datasets with proper date splits
    train_dataset = WindParkDataset(
        filepath_era5=cfg.ERA5_PATH,  # use the old era5 path here to allow for 6h frequency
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
    Main training function for fine-tuning on real wind park data.

    Orchestrates the complete training pipeline: sets up logging (rank 0 only),
    creates dataloaders, loads model, configures optimizer/scheduler with checkpoint
    resumption support, runs training with wind park masking, and tests best model.

    Parameters
    ----------
    rank : int
        Global process rank (0 to world_size-1). Rank 0 handles logging/checkpoints.
    args : Namespace
        Command-line arguments containing:
        - type_net: Model type identifier
        - dist: Whether distributed training is enabled
        - start_epoch: Starting epoch number
    local_rank : int
        Local GPU rank on current node.
    world_size : int
        Total number of processes in distributed training.

    Returns
    -------
    None
        Training results saved to disk. Best model tested automatically (rank 0 only).

    Notes
    -----
    Uses ReduceLROnPlateau scheduler (factor=0.5, patience=3). Training uses
    `use_windpark_mask=True` to exclude missing data from loss calculation.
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
        checkpoint = torch.load(
            cfg.POWER.CHECKPOINT, map_location=device, weights_only=False
        )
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
    Evaluate the best model checkpoint on wind park test dataset.

    Loads the best model (lowest validation loss) and evaluates it on test data
    with wind park masking enabled to exclude missing data from metrics.

    Parameters
    ----------
    test_loader : data.DataLoader
        Test dataset DataLoader.
    logger : logging.Logger
        Logger instance for output (may be replaced with new logger).
    device : torch.device
        CUDA device for model loading and inference.
    args : Namespace
        Command-line arguments containing type_net for output path construction.

    Returns
    -------
    None
        Test results are logged and saved to output directory.

    Notes
    -----
    Best model expected at: `{output_path}/models/best_model.pth`
    Uses `use_windpark_mask=True` to handle sparse/missing wind park data.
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
