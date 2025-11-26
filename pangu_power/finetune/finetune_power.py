import os
import sys
from argparse import Namespace
from typing import List, Tuple
import torch
from torch.optim import AdamW
from torch.optim.adam import Adam
from torch.utils.data.distributed import DistributedSampler
from torch.distributed import init_process_group, destroy_process_group, get_world_size
from torch.nn.parallel import DistributedDataParallel as DDP
from torch import nn
from torch.utils import data
import argparse
import logging
from tensorboardX import SummaryWriter
from peft import LoraConfig, get_peft_model  # type: ignore

from ..era5_data import utils
from ..era5_data import energy_dataset
from ..era5_data.config import cfg
from ..models.train_power import train
from ..models.test_power import test, test_baseline
from ..models.pangu_power import (
    PanguPowerPatchRecovery,
    PanguPowerConv,
)
from ..models.pangu_model import PanguModel


"""
Fine-tuning module for Pangu-Weather models on power generation forecasting.

This module provides utilities for fine-tuning Pangu-Weather-based models on energy
datasets using parameter-efficient fine-tuning. 
It handles distributed training setup, model loading with checkpoint support,
and training/testing orchestration.
"""


def _setup_lora(
    model: torch.nn.Module, modules_to_save: List[str], is_checkpoint: bool = False
) -> torch.nn.Module:
    """Sets up LoRA for the model

    Parameters
    ----------
    model : torch.nn.Module
        The base model to apply LoRA to.
    modules_to_save : List[str]
        List of module names (or prefixes) that should remain trainable without
        LoRA adapters. These are typically task-specific layers like output heads.
    is_checkpoint : bool, optional
        If True, indicates this is for loading a checkpoint. Currently uses the
        same configuration as non-checkpoint case. In the false case, LoRA config needs to manually
        matched the checkpoints LoRA config.
        Default is False.

    Returns
    -------
    torch.nn.Module
        A PEFT model with LoRA adapters applied. The model uses configuration
        from `cfg.LORA` (rank, alpha, dropout).

    Notes
    -----
    When loading from checkpoint, ensure `cfg.LORA.R` and `cfg.LORA.LORA_ALPHA`
    match the checkpoint's values, as these cannot be automatically inferred.
    Changing these values between checkpoint loading and continuation will cause
    errors. The alpha parameter is typically set to 2*r in most configurations.
    """

    # Get all linear layers in the model. They will be tuned by LoRA.
    target_modules = []
    for n, m in model.named_modules():
        # Exclude modules that are themselves or children of modules_to_save
        if not any(n == mod or n.startswith(mod + ".") for mod in modules_to_save):
            if isinstance(m, nn.Linear):
                # # if its the upsample or downsample layer, use lora
                # if "upsample" in n or "downsample" in n:
                #     print(f"Adding {n} to target modules")
                target_modules.append(n)

    if not is_checkpoint:
        config = LoraConfig(
            r=cfg.LORA.R,
            lora_alpha=cfg.LORA.LORA_ALPHA,
            target_modules=target_modules,
            lora_dropout=cfg.LORA.LORA_DROPOUT,
            modules_to_save=modules_to_save,
        )
    else:
        # currently one has to hardcode this case regarding . TODO: use the workflow from huggingface also for saving the adapter separately
        # dimension currently can only be looked up in the checkpoint, because of the way the checkpoint is saved
        # alpha can't even be seen in the checkpoint, but is most of the time 2*r
        # this loading will fail if you change r or alpha between loading the checkpoint and continuing
        # in this case manually set r and alpha to what the checkpoint had
        config = LoraConfig(
            r=cfg.LORA.R,
            lora_alpha=cfg.LORA.LORA_ALPHA,
            target_modules=target_modules,
            lora_dropout=cfg.LORA.LORA_DROPOUT,
            modules_to_save=modules_to_save,
        )

    peft_model = get_peft_model(model, config)  # type: ignore
    return peft_model


def load_model(device: torch.device) -> torch.nn.Module:
    """
    Load and configure the model for fine-tuning based on configuration settings.

    This function handles the complete model initialization pipeline:
    1. Instantiates the model architecture specified in `cfg.POWER.MODEL_TYPE`
    2. Loads weights from checkpoint (if `cfg.POWER.USE_CHECKPOINT` is True) or
       initializes from Pangu-Weather pretrained weights
    3. Applies LoRA adapters if `cfg.POWER.LORA` is True
    4. Sets trainable parameters based on model type

    Parameters
    ----------
    device : torch.device
        Device to load the model on (typically CUDA).

    Returns
    -------
    torch.nn.Module
        The configured model ready for training. May be wrapped with LoRA adapters
        or have specific layers set as trainable based on configuration.

    Notes
    -----
    Supported model types:
    - "PanguPowerPatchRecovery": Fine-tunes only `_output_power_layer`
    - "PanguPowerPatchRecoveryUpsample": Fine-tunes `_output_power_layer` and `upsample`
    - "PanguPowerConv": Fine-tunes only `_conv_power_layers`
    - "PanguPowerConvSigmoid": Fine-tunes only `_conv_power_layers`

    Checkpoint handling:
    - Dictionary checkpoints (e.g., best_checkpoint.pth) contain state_dict under "model" key
    - Full model checkpoints (e.g., best_model.pth) are model objects themselves
    - If checkpoint contains LoRA weights, they are merged into base weights before
      setting up new training configuration (unless continuing with LoRA)
    """

    model_type = cfg.POWER.MODEL_TYPE
    req_grad_layers = []

    # Select correct model
    if model_type == "PanguPowerPatchRecovery":
        model = PanguPowerPatchRecovery(device=device).to(device)
        # Only finetune the last layer
        req_grad_layers = ["_output_power_layer"]

    elif model_type == "PanguPowerPatchRecoveryUpsample":
        model = PanguPowerPatchRecovery(device=device).to(device)
        # Finetune last two layers (output_power_layer and upsample)
        # this probably does not work as intended by him, because the set_requires_grad function is not called 2 times, resetting the first layer
        req_grad_layers = ["_output_power_layer", "upsample"]

    elif model_type == "PanguPowerConv":
        model = PanguPowerConv(device=device).to(device)
        # Only finetune the last layer
        req_grad_layers = ["_conv_power_layers"]

    elif model_type == "PanguPowerConvSigmoid":
        model = PanguPowerConv(device=device).to(device)
        # Only finetune the last layer
        req_grad_layers = ["_conv_power_layers"]

    else:
        raise ValueError(f"Model not found: {model_type}")

    # Load specified checkpoint
    if cfg.POWER.USE_CHECKPOINT:
        checkpoint = torch.load(
            cfg.POWER.CHECKPOINT, map_location=device, weights_only=False
        )

        """
        If the checkpoint is a dictionary (like best_checkpoint.pth), the
        model architecture must be set up before loading the state dictionary.
        This allows loading checkpoints that either include or exclude LoRA
        weights and continuing training with or without LoRA accordingly.  If
        the checkpoint is a full model object (like best_model.pth), it already
        contains the correct architecture and requires only moving to the
        target device.
        """

        if isinstance(checkpoint, dict):
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint.state_dict()

        # Detect LoRA weights
        ckpt_has_lora = any("lora_" in k for k in state_dict.keys())

        # IMPORTANT: if the checkpoint has LoRA OR you plan to use LoRA now,
        # you MUST build the same LoRA+modules_to_save structure BEFORE loading.
        if cfg.POWER.LORA or ckpt_has_lora:
            # Ensure patch-recovery modules are wrapped as modules_to_save
            if ckpt_has_lora:
                model = _setup_lora(model, req_grad_layers, is_checkpoint=True)

            incompatible = model.load_state_dict(state_dict, strict=False)
            if getattr(incompatible, "missing_keys", None) or getattr(
                incompatible, "unexpected_keys", None
            ):
                print("[load_model] Incompatible keys when loading:")
                print("  missing:", getattr(incompatible, "missing_keys", []))
                print("  unexpected:", getattr(incompatible, "unexpected_keys", []))

            if ckpt_has_lora:
                # You want to train e.g. patch-recovery without LoRA effects, but after loading Lora Checkpoint:
                # bake LoRA into the base weights and remove the adapters
                try:
                    model = model.merge_and_unload()
                except AttributeError:
                    # Older peft versions – fallback: require peft>=0.6 for merge_and_unload
                    raise RuntimeError(
                        "PEFT merge_and_unload() not available; please upgrade PEFT."
                    )

            if not cfg.POWER.LORA:

                # Now set grads only for your patch layer(s)
                set_requires_grad(model, req_grad_layers)
                _debug_print_trainables(model)
            else:
                # You are training with LoRA this run: freeze everything except requested layers if you want
                model = _setup_lora(model, req_grad_layers)

        else:
            # No LoRA in ckpt and none desired now – plain load
            incompatible = model.load_state_dict(state_dict, strict=True)
            set_requires_grad(model, req_grad_layers)

        # Initialize model w/ pangu weights
    else:
        model.load_pangu_state_dict(device)
        if cfg.POWER.LORA:
            model = _setup_lora(model, req_grad_layers)
        else:
            set_requires_grad(model, req_grad_layers)

    return model


def _debug_print_trainables(model: torch.nn.Module) -> None:
    """
    Print information about trainable parameters in the model.

    Iterates through all model parameters and prints the names and shapes of
    parameters that have `requires_grad=True`. Also prints a summary showing
    the total number of trainable parameters versus total parameters.

    Parameters
    ----------
    model : torch.nn.Module
        The model to inspect for trainable parameters.

    Returns
    -------
    None
        Prints output to stdout.

    Notes
    -----
    This is a debugging utility function used to verify that only intended
    layers are set as trainable during fine-tuning.
    """
    n_all = n_train = 0
    for n, p in model.named_parameters():
        n_all += p.numel()
        if p.requires_grad:
            print("TRAINABLE:", n, tuple(p.shape))
            n_train += p.numel()
    print(f"[trainable params] {n_train:,} / {n_all:,}")


def ddp_setup() -> Tuple[int, int, int]:
    """
    Initialize distributed data parallel (DDP) training environment.

    Reads distributed training environment variables (RANK, WORLD_SIZE, LOCAL_RANK)
    set by `torchrun` and initializes the process group using NCCL backend.
    Validates CUDA availability and GPU count before setup.

    Returns
    -------
    Tuple[int, int, int]
        A tuple containing (rank, world_size, local_rank):
        - rank: Global process rank (0 to world_size-1)
        - world_size: Total number of processes
        - local_rank: Local GPU index on this node (0 to num_gpus-1)

    Raises
    ------
    RuntimeError
        If distributed environment variables are not found (not run with torchrun),
        if CUDA is not available, or if local_rank exceeds available GPU count.

    Notes
    -----
    This function must be called before creating any CUDA tensors or models.
    The process group is initialized using the "env://" init method, which reads
    MASTER_ADDR and MASTER_PORT from environment variables.
    """
    try:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    except KeyError:
        raise RuntimeError(
            "Distributed environment variables not found. "
            "Did you forget to run with `torchrun`?"
        )

    master_addr = os.environ.get("MASTER_ADDR", "unknown")
    master_port = os.environ.get("MASTER_PORT", "unknown")

    print(
        f"[Rank {rank}] Local Rank: {local_rank}, Master: {master_addr}:{master_port}, World Size: {world_size}"
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. This script requires at least one GPU."
        )

    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"Local rank {local_rank} is invalid. Available GPUs: {torch.cuda.device_count()}"
        )

    torch.cuda.set_device(local_rank)
    init_process_group("nccl", rank=rank, world_size=world_size, init_method="env://")
    return rank, world_size, local_rank


def create_dataloader(
    start: str,
    end: str,
    freq: str,
    horizon: int,
    batch_size: int,
    shuffle: bool,
    distributed: bool = False,
) -> data.DataLoader:
    """
    Create a DataLoader for the EnergyDataset with optional distributed sampling.

    Instantiates an EnergyDataset with the specified temporal parameters and creates
    a DataLoader. If `distributed=True`, uses a DistributedSampler to ensure each
    process sees a different subset of data.

    Parameters
    ----------
    start : str
        Start date for the dataset in format "YYYYMMDD".
    end : str
        End date for the dataset in format "YYYYMMDD".
    freq : str
        Sampling frequency (e.g., "6h", "12h", "24h").
    horizon : int
        Forecast horizon in hours. Determines the time difference between input
        and target samples.
    batch_size : int
        Number of samples per batch.
    shuffle : bool
        Whether to shuffle the data. Note: when using DistributedSampler, shuffling
        is controlled by the sampler (always True in distributed mode).
    distributed : bool, optional
        If True, creates a DistributedSampler for multi-GPU training. Default is False.

    Returns
    -------
    data.DataLoader
        Configured DataLoader with the specified batch size, shuffling, and
        optional distributed sampling. Uses 0 workers and no pin_memory.

    Notes
    -----
    The DataLoader always drops the last incomplete batch (`drop_last=True`).
    Data paths (ERA5_PATH, POWER_PATH) are read from the config file.
    """
    dataset = energy_dataset.EnergyDataset(
        filepath_era5=cfg.ERA5_PATH,
        filepath_power=cfg.POWER_PATH,
        startDate=start,
        endDate=end,
        freq=freq,
        horizon=horizon,
    )
    if not distributed:
        return data.DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            drop_last=True,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=False,
        )
    train_sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
    return data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
        sampler=train_sampler,
    )


def set_requires_grad(model: torch.nn.Module, req_grad_layers: List[str]) -> None:
    """
    Configure which model parameters should be trainable during fine-tuning.

    First freezes all parameters by setting `requires_grad=False`, then unfreezes
    parameters whose names contain any of the strings in `req_grad_layers`.
    This enables selective fine-tuning of specific layers while keeping the rest
    of the model frozen.

    Parameters
    ----------
    model : torch.nn.Module
        The model whose parameters' `requires_grad` attributes will be modified.
    req_grad_layers : List[str]
        List of layer name substrings. Any parameter whose name contains any of
        these substrings will have `requires_grad=True`. All other parameters
        will have `requires_grad=False`.

    Returns
    -------
    None
        Modifies the model in-place.

    Notes
    -----
    The matching is done using substring matching (`layer in name`), so partial
    matches will work. For example, if `req_grad_layers=["output"]`, parameters
    named "output_layer.weight" and "output_layer.bias" will both be unfrozen.
    """

    for param in model.parameters():
        param.requires_grad = False

    for layer in req_grad_layers:
        for name, param in model.named_parameters():
            if layer in name:
                param.requires_grad = True


def setup_writer(output_path: str) -> SummaryWriter:
    """
    Initialize a TensorBoard SummaryWriter for training metrics logging.

    Creates a "writer" subdirectory in the output path and initializes a
    SummaryWriter instance for logging training/validation metrics, losses,
    and other information to TensorBoard.

    Parameters
    ----------
    output_path : str
        Base directory path where training outputs are saved. The writer will
        create a "writer" subdirectory here.

    Returns
    -------
    SummaryWriter
        Configured TensorBoard SummaryWriter instance ready for logging.

    Notes
    -----
    The writer directory is created if it doesn't exist. Logs can be viewed
    using `tensorboard --logdir <writer_path>`.
    """
    writer_path = os.path.join(output_path, "writer")
    if not os.path.exists(writer_path):
        os.mkdir(writer_path)
    writer = SummaryWriter(writer_path)
    return writer


def setup_logger(type_net: str, horizon: int, output_path: str) -> logging.Logger:
    """
    Configure a logger for training/testing output.

    Creates a logger with a name combining the model type and horizon, and
    configures it to write to a log file in the output directory.

    Parameters
    ----------
    type_net : str
        Model type identifier (e.g., "PanguPowerPatchRecovery"). Used as part
        of the logger name.
    horizon : int
        Forecast horizon value (typically 24). Included in the logger name and
        log filename.
    output_path : str
        Directory path where the log file will be saved.

    Returns
    -------
    logging.Logger
        Configured logger instance. Log file will be named "{type_net}{horizon}.log"
        in the output_path directory.

    Notes
    -----
    The logger name format is "{type_net}{horizon}" (e.g., "PanguPowerPatchRecovery24").
    Logging configuration is handled by `utils.logger_info()`.
    """
    logger_name = type_net + str(horizon)
    utils.logger_info(logger_name, os.path.join(output_path, logger_name + ".log"))
    logger = logging.getLogger(logger_name)
    return logger


def main(rank: int, args: argparse.Namespace, local_rank: str) -> None:
    """
    Main training function for fine-tuning Pangu-Weather models on power generation.

    Orchestrates the complete training pipeline:
    1. Sets up output directories, logging, and TensorBoard (rank 0 only)
    2. Creates train and validation dataloaders
    3. Loads and configures the model (with optional DDP wrapping)
    4. Sets up optimizer and learning rate scheduler
    5. Handles checkpoint resumption (optimizer, scheduler, epoch)
    6. Runs the training loop
    7. Cleans up distributed process group

    Parameters
    ----------
    rank : int
        Global process rank in distributed training (0 to world_size-1).
        Rank 0 handles logging and checkpoint saving.
    args : argparse.Namespace
        Command-line arguments containing:
        - type_net: Model type identifier
        - dist: Whether distributed training is enabled
        - start_epoch: Starting epoch number (for resumption)
    local_rank : str
        Local GPU rank on the current node (as string). Used to set CUDA device. -> identical to rank in single node training

    Returns
    -------
    None
        Training results are saved to disk (checkpoints, logs, TensorBoard).

    Notes
    -----
    The function uses a MultiStepLR scheduler with milestones at epochs 25 and 50,
    reducing learning rate by factor 0.5 at each milestone. If resuming from checkpoint,
    the scheduler state is restored; otherwise, it's aligned to the start_epoch if > 1.
    All configuration is read from the `cfg` module (config.py).
    """

    output_path = os.path.join(cfg.PG_OUT_PATH, args.type_net, str(cfg.PG.HORIZON))

    if rank == 0:
        utils.mkdirs(output_path)
        writer = setup_writer(output_path)
        logger = setup_logger(args.type_net, cfg.PG.HORIZON, output_path)
        logger.info(f"Start finetuning {args.type_net} on energy dataset")
    else:
        writer = None
        logger = None

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    train_dataloader = create_dataloader(
        cfg.PG.TRAIN.START_TIME,
        cfg.PG.TRAIN.END_TIME,
        cfg.PG.TRAIN.FREQUENCY,
        cfg.PG.HORIZON,
        cfg.PG.TRAIN.BATCH_SIZE,
        True,
        args.dist,
    )

    val_dataloader = create_dataloader(
        cfg.PG.VAL.START_TIME,
        cfg.PG.VAL.END_TIME,
        cfg.PG.VAL.FREQUENCY,
        cfg.PG.HORIZON,
        cfg.PG.VAL.BATCH_SIZE,
        False,
        args.dist,
    )

    model = load_model(device)
    if args.dist:
        model = DDP(model, device_ids=[local_rank])

    # If static graph is not set, LoRA returns errors.
    if cfg.POWER.LORA:
        model._set_static_graph()

    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.PG.TRAIN.LR,
        weight_decay=cfg.PG.TRAIN.WEIGHT_DECAY,
    )
    if rank == 0:
        msg = "\n"
        msg += utils.torch_summarize(model, show_weights=False)
        logger.info(msg)

    # Print test name again after model summary (it is very long)
    if rank == 0:
        logger.info(f"Start finetuning {args.type_net} on energy dataset")

    torch.set_num_threads(cfg.GLOBAL.NUM_THREADS)

    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[25, 50], gamma=0.5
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

    # Align LR schedule if we did NOT resume scheduler state.
    # Keep user-provided start_epoch as-is
    if not resumed and start_epoch > 1:
        for ep in range(start_epoch - 1):
            lr_scheduler.step(ep)

    try:
        model = train(
            model,
            train_loader=train_dataloader,
            val_loader=val_dataloader,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            res_path=output_path,
            writer=writer,
            logger=logger,
            start_epoch=start_epoch,
            rank=rank,
            device=device,
        )
    finally:
        destroy_process_group()


def test_best_model(args: argparse.Namespace, local_rank: str) -> None:
    """
    Evaluate the best model checkpoint on the test dataset.

    Loads the model checkpoint with the lowest validation loss (saved as
    "best_model.pth" during training) and evaluates it on the test dataset.
    This function is typically called after training completes.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments containing:
        - type_net: Model type identifier (used for output path and logger name)
    local_rank : str
        Local GPU rank as string. Used to set the CUDA device for model loading
        and inference.

    Returns
    -------
    None
        Test results are logged and saved to the output directory.

    Notes
    -----
    The best model is expected to be saved at:
    `{output_path}/models/best_model.pth`
    Test dataset configuration (start/end dates, frequency, batch size) is read
    from `cfg.PG.TEST`. The test is run without windpark mask filtering.
    """
    output_path = os.path.join(cfg.PG_OUT_PATH, args.type_net, str(cfg.PG.HORIZON))
    utils.mkdirs(output_path)
    logger = setup_logger(args.type_net.split("/")[-1], cfg.PG.HORIZON, output_path)
    logger.info(f"Begin testing: {args.type_net}")
    device = torch.device(f"cuda:{local_rank}")

    best_model = torch.load(
        os.path.join(output_path, "models/best_model.pth"),
        map_location=device,
        weights_only=False,
    ).to(device)

    test_dataloader = create_dataloader(
        cfg.PG.TEST.START_TIME,
        cfg.PG.TEST.END_TIME,
        cfg.PG.TEST.FREQUENCY,
        cfg.PG.HORIZON,
        cfg.PG.TEST.BATCH_SIZE,
        False,
    )

    test(
        test_loader=test_dataloader,
        model=best_model,
        device=device,
        res_path=output_path,
        logger=logger,
        use_windpark_mask=False,
    )


def test_baselines(args: Namespace, local_rank: str, baseline_type: str) -> None:
    """
    Evaluate baseline prediction methods on the test dataset.

    Loads a pretrained Pangu-Weather model and uses it to generate baseline
    predictions using simple methods (formula-based, persistence, or mean).
    This provides a reference point for comparing fine-tuned model performance.

    Parameters
    ----------
    args : Namespace
        Command-line arguments containing:
        - type_net: Model type identifier (used for output path)
        - dist: Whether to use distributed evaluation (wraps model with DDP)
    local_rank : str
        Local GPU rank as string. Used to set CUDA device.
    baseline_type : str
        Type of baseline method to use. Supported values:
        - "formula": Uses a physics-based formula for power prediction
        - "persistence": Uses the current power value as forecast
        - "mean": Uses the mean historical power value

    Returns
    -------
    None
        Baseline evaluation results are saved to the output directory.

    Notes
    -----
    The pretrained Pangu-Weather model is loaded from `cfg.PG.BENCHMARK.PRETRAIN_24_torch`.
    The model is used to generate weather forecasts, which are then converted to
    power predictions using the specified baseline method.
    """
    output_path = os.path.join(cfg.PG_OUT_PATH, args.type_net, str(cfg.PG.HORIZON))
    utils.mkdirs(output_path)
    logger = setup_logger(args.type_net, cfg.PG.HORIZON, output_path)
    logger.info("Begin testing...")
    device = torch.device(f"cuda:{local_rank}")

    test_dataloader = create_dataloader(
        cfg.PG.TEST.START_TIME,
        cfg.PG.TEST.END_TIME,
        cfg.PG.TEST.FREQUENCY,
        cfg.PG.TEST.BATCH_SIZE,
        False,
    )

    pangu_model = PanguModel(device=device).to(device)

    checkpoint = torch.load(
        cfg.PG.BENCHMARK.PRETRAIN_24_torch, weights_only=False, map_location=device
    )
    pangu_model.load_state_dict(checkpoint["model"])

    if args.dist:
        pangu_model = DDP(pangu_model, device_ids=[local_rank])

    test_baseline(
        test_loader=test_dataloader,
        pangu_model=pangu_model,
        device=device,
        res_path=output_path,
        baseline_type=baseline_type,
    )
