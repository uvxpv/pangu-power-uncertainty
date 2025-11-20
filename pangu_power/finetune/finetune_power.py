import os
import sys
from argparse import Namespace
from typing import List
import torch
from torch.optim import AdamW
from torch.optim.adam import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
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
Finetune pangu_power on the energy dataset
"""


def _setup_lora(
    model: torch.nn.Module, modules_to_save: List[str], is_checkpoint: bool = False
) -> torch.nn.Module:
    """Sets up LoRA for the model

    Parameters
    ----------
    model : torch.nn.Module
        The model to set up LoRA for.
    modules_to_save : List[str]
        The model with LoRA setup.

    Returns
    -------
    torch.nn.Module
        Returns a Peft model, as specified in the config file.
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
        # currently one has to hardcode this case. TODO: use the workflow from huggingface also for saving the adapter separately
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
    """Loads the model specified in the config file. Will also wrap model w/ LoRA if set in config.

    Parameters
    ----------
    device : torch.device
        torch device to load the model on

    Returns
    -------
    torch.nn.Module
        The loaded model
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
                # call after set_requires_grad(...)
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


def _debug_print_trainables(model):
    n_all = n_train = 0
    for n, p in model.named_parameters():
        n_all += p.numel()
        if p.requires_grad:
            print("TRAINABLE:", n, tuple(p.shape))
            n_train += p.numel()
    print(f"[trainable params] {n_train:,} / {n_all:,}")


def ddp_setup():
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
    """Creates a DataLoader for the energy dataset. If distributed is set to True, the DataLoader will be created with a DistributedSampler.

    Parameters
    ----------
    start : str
        Start date for the dataset
    end : str
        End date for the dataset
    freq : str
        Frequency of the data
    horizon : int
        Forecast horizon for the dataset (in hours)
    batch_size : int
        Batch size for the DataLoader
    shuffle : bool
        Whether to shuffle the data
    distributed : bool, optional
        Whether to use a DistributedSampler, by default False

    Returns
    -------
    data.DataLoader
        The DataLoader for the energy dataset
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
    """Sets the `requires_grad` attribute of the parameters in the model.
    This function will first set `requires_grad` to False for all parameters in the model.
    Then, it will set `requires_grad` to True for all parameters whose names contain the specified `layer_name`.

    Parameters
    ----------
    model : torch.nn.Module
        The neural network model whose parameters' `requires_grad` attribute will be modified.
    req_grad_layers : List[str]
        The names of the layers whose parameters should have `requires_grad` set to True.
    """

    for param in model.parameters():
        param.requires_grad = False

    for layer in req_grad_layers:
        for name, param in model.named_parameters():
            if layer in name:
                param.requires_grad = True


def setup_writer(output_path: str) -> SummaryWriter:
    """Set up a SummaryWriter for logging.

    Parameters
    ----------
    output_path : str
        The path to the directory where the writer will save logs.

    Returns
    -------
    SummaryWriter
        An instance of SummaryWriter for logging.
    """
    writer_path = os.path.join(output_path, "writer")
    if not os.path.exists(writer_path):
        os.mkdir(writer_path)
    writer = SummaryWriter(writer_path)
    return writer


def setup_logger(type_net: str, horizon: int, output_path: str) -> logging.Logger:
    """Sets up the logger

    Parameters
    ----------
    type_net : str
        Used as the name of the logger.
    horizon : int
        The horizon value to be included in the logger name. Typically 24.
    output_path : str
        The path where the log file will be saved.

    Returns
    -------
    logging.Logger
        The configured logger instance.
    """
    logger_name = type_net + str(horizon)
    utils.logger_info(logger_name, os.path.join(output_path, logger_name + ".log"))
    logger = logging.getLogger(logger_name)
    return logger


def main(rank: int, args: argparse.Namespace, local_rank: str) -> None:
    """Main function to set up and run the fine-tuning process for the energy dataset.

    Parameters
    ----------
    rank : int
        The rank of the current process in the distributed setup.
    args : argparse.Namespace
        Command-line arguments containing configuration parameters.
    world_size : int
        Total number of processes participating in the distributed training.

    Returns
    -------
    None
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
    """Tests the best model (model that has the lowest validation loss) on the test dataset.

    Parameters
    ----------
    args : argparse.Namespace
        The arguments containing the configuration for testing the model. Is called after training.
    local_rank : str
        The local rank of the current process in the distributed setup.

    Returns
    -------
    None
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
    """Test the performance of baseline models.

    Parameters
    ----------
    args : Namespace
        Contains passed arguments when starting the script.
    local_rank : str
        The local rank of the current process in the distributed setup.
    baseline_type : str
        Specifies the type of baseline prediction, can be "formula", "persistence" or "mean".

    Returns
    -------
    None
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
