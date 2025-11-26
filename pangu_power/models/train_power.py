import os
import copy
import torch
from torch import nn
import torch.distributed as dist
import warnings
from typing import Tuple, Dict, List, Union, Optional
import logging
from tensorboardX import SummaryWriter

from ..era5_data import utils, utils_data
from ..era5_data.config import cfg
from ..models.baseline_formula import BaselineFormula


warnings.filterwarnings(
    "ignore",
    message="None of the inputs have requires_grad=True. Gradients will be None",
)

warnings.filterwarnings(
    "ignore",
    message="Attempting to use hipBLASLt on an unsupported architecture! Overriding blas backend to hipblas",
)


def load_land_sea_mask(
    device: torch.device, mask_type: str = "sea", fill_value: int = 0
) -> torch.Tensor:
    """
    Load the land-sea mask. Used to mask out land points in the loss calculation.

    Parameters
    ----------
    device : torch.device
        The device to load the mask onto.
    mask_type : str, optional
        The type of mask to load, by default "sea", can also be "land".
    fill_value : int, optional
        The value to fill the rest of the mask with, by default 0.

    Returns
    -------
    torch.Tensor
        The loaded land-sea mask.
    """
    return utils_data.loadLandSeaMask(
        device, mask_type=mask_type, fill_value=fill_value
    )


def model_inference_power(
    model: nn.Module,
    input: torch.Tensor,
    input_surface: torch.Tensor,
    aux_constants: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    Run inference with a power prediction model.

    Parameters
    ----------
    model : nn.Module
        Power prediction model (e.g., PanguPowerPatchRecovery, PanguPowerConv).
    input : torch.Tensor
        Upper-level weather input tensor.
    input_surface : torch.Tensor
        Surface-level weather input tensor.
    aux_constants : Dict[str, torch.Tensor]
        Dictionary containing weather_statistics, constant_maps, and const_h.

    Returns
    -------
    torch.Tensor
        Predicted power capacity factors.
    """
    output_power = model(
        input,
        input_surface,
        aux_constants["weather_statistics"],
        aux_constants["constant_maps"],
        aux_constants["const_h"],
    )

    return output_power


def model_inference_pangu(
    model: nn.Module,
    input: torch.Tensor,
    input_surface: torch.Tensor,
    aux_constants: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run inference with Pangu-Weather model and denormalize outputs.

    Parameters
    ----------
    model : nn.Module
        Pangu-Weather model instance.
    input : torch.Tensor
        Upper-level weather input tensor.
    input_surface : torch.Tensor
        Surface-level weather input tensor.
    aux_constants : Dict[str, torch.Tensor]
        Dictionary containing weather_statistics, constant_maps, const_h,
        and weather_statistics_last for denormalization.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        (output_upper, output_surface) denormalized to original data range.
    """
    output_upper, output_surface = model(
        input,
        input_surface,
        aux_constants["weather_statistics"],
        aux_constants["constant_maps"],
        aux_constants["const_h"],
    )

    # Transfer to the output to the original data range
    output_upper, output_surface = utils_data.normBackData(
        output_upper, output_surface, aux_constants["weather_statistics_last"]
    )

    return output_upper, output_surface


def baseline_inference(
    input_power: torch.Tensor,
    mean_power: torch.Tensor,
    output_upper: Optional[torch.Tensor] = None,
    output_surface: Optional[torch.Tensor] = None,
    baseline_formula: Optional[BaselineFormula] = None,
    type: str = "persistence",
) -> torch.Tensor:
    """
    Generate baseline power predictions using simple methods.

    Supported baseline types:
    - "persistence": Uses input power as prediction (no change forecast).
    - "mean": Uses mean historical power per grid point.
    - "formula": Uses physics-based formula with Pangu weather forecasts.

    Parameters
    ----------
    input_power : torch.Tensor
        Power capacity factor at time t.
    mean_power : torch.Tensor
        Mean power per grid point (for "mean" baseline).
    output_upper : Optional[torch.Tensor], optional
        Upper-level Pangu model output for formula baseline. Required if type="formula".
    output_surface : Optional[torch.Tensor], optional
        Surface-level Pangu model output for formula baseline. Required if type="formula".
    baseline_formula : Optional[BaselineFormula], optional
        Formula model instance for formula baseline. Required if type="formula".
    type : str, optional
        Baseline type: "persistence", "mean", or "formula". Default is "persistence".

    Returns
    -------
    torch.Tensor
        Forecasted power capacity factor at time t+horizon.

    Raises
    ------
    AssertionError
        If type="formula" but required inputs are None.
    NotImplementedError
        If baseline type is not supported.
    """

    if type == "persistence":
        return input_power
    elif type == "mean":
        return mean_power
    elif type == "formula":
        assert (
            output_surface is not None
        ), "output_surface must be provided for formula baseline."
        assert (
            output_upper is not None
        ), "output_upper must be provided for formula baseline."
        assert (
            baseline_formula is not None
        ), "baseline_formula model must be provided for formula baseline."

        # baseline_formula.eval()
        return baseline_formula(output_upper, output_surface)

    raise NotImplementedError(f"Baseline type {type} not implemented.")


def calculate_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    criterion: nn.Module,
    lsm_expanded: torch.Tensor,
    windpark_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Calculate masked loss excluding invalid data points.

    Applies land-sea mask (excludes land points) and optionally wind park mask
    (excludes missing wind park data). Loss is computed only on valid points
    and averaged.

    Parameters
    ----------
    output : torch.Tensor
        Model predictions (power capacity factors).
    target : torch.Tensor
        Target power capacity factors.
    criterion : nn.Module
        Loss function (should use reduction="none").
    lsm_expanded : torch.Tensor
        Land-sea mask where 0=land (excluded), non-zero=sea (included).
    windpark_mask : Optional[torch.Tensor]
        Wind park availability mask (1=available, 0=missing). If provided,
        combined with land-sea mask.

    Returns
    -------
    torch.Tensor
        Scalar loss value (mean over valid points). Returns 0.0 if no valid points.
    """
    mask_not_zero = ~(lsm_expanded == 0)
    mask_not_zero = mask_not_zero.unsqueeze(1)

    # Apply wind park mask if provided
    if windpark_mask is not None:
        # Combine with wind park availability mask
        mask_not_zero = mask_not_zero & (windpark_mask > 0)

    # Only calculate loss where we have valid data
    if mask_not_zero.any():
        loss = criterion(output[mask_not_zero], target[mask_not_zero])
        return torch.mean(loss)
    else:
        print("#" * 40)
        print("This should not happen! No valid points")
        print("#" * 40)
        # Return zero loss if no valid points (shouldn't happen but safety check)
        return output.sum() * 0.0


def visualize(
    output_power: torch.Tensor,
    target_power: torch.Tensor,
    input_surface: torch.Tensor,
    input_upper: torch.Tensor,
    target_surface: torch.Tensor,
    target_upper: torch.Tensor,
    step: str,
    path: str,
    input_power: Optional[torch.Tensor] = None,
    epoch: Optional[int] = None,
    use_windpark_mask: bool = False,
) -> None:
    """
    Generate visualization plots for power predictions and weather data.

    Loads pre-generated Pangu weather outputs and creates visualization plots
    comparing predictions, targets, and weather conditions. See `utils.visualize_all`
    for detailed documentation.

    Parameters
    ----------
    output_power : torch.Tensor
        Model power predictions.
    target_power : torch.Tensor
        Target power values.
    input_surface : torch.Tensor
        Input surface weather data.
    input_upper : torch.Tensor
        Input upper-level weather data.
    target_surface : torch.Tensor
        Target surface weather data.
    target_upper : torch.Tensor
        Target upper-level weather data.
    step : str
        Time step identifier for loading pre-generated Pangu outputs.
    path : str
        Directory path to save visualization plots.
    input_power : Optional[torch.Tensor], optional
        Input power values for visualization. Default is None.
    epoch : Optional[int], optional
        Epoch number to include in plot filenames. Default is None.
    use_windpark_mask : bool, optional
        Whether to use wind park mask when loading Pangu outputs. Default is False.

    Returns
    -------
    None
        Plots are saved to disk.
    """
    if input_power is not None:
        input_power = input_power.detach().cpu().squeeze()

    # Load pre-generated pangu outputs for visualization
    output_upper, output_surface = utils.load_pangu_output(step, use_windpark_mask)

    utils.visualize_all(
        output_power.detach().cpu().squeeze(),
        target_power.detach().cpu().squeeze(),
        input_surface.detach().cpu().squeeze(),
        input_upper.detach().cpu().squeeze(),
        output_surface.detach().cpu().squeeze(),
        output_upper.detach().cpu().squeeze(),
        target_surface.detach().cpu().squeeze(),
        target_upper.detach().cpu().squeeze(),
        step=step,
        path=path,
        input_power=input_power,
        epoch=epoch,
    )


def save_output_pth(
    output_upper: torch.Tensor,
    output_surface: torch.Tensor,
    target_time: str,
    res_path: str,
) -> None:
    """
    Save Pangu weather output tensors to .pth files for visualization.

    Saves upper-level and surface-level weather forecasts from Pangu model.
    Only needed when Pangu outputs are not pre-generated (e.g., when test date
    range changes).

    Parameters
    ----------
    output_upper : torch.Tensor
        Upper-level Pangu weather output tensor.
    output_surface : torch.Tensor
        Surface-level Pangu weather output tensor.
    target_time : str
        Target time string used to name output files (format: "YYYYMMDDHH").
    res_path : str
        Directory path where output files will be saved (creates "model_output" subdirectory).

    Returns
    -------
    None
        Files saved as `output_upper_{target_time}.pth` and `output_surface_{target_time}.pth`.
    """

    output_path = os.path.join(res_path, "model_output")
    utils.mkdirs(output_path)
    torch.save(
        output_upper, os.path.join(output_path, f"output_upper_{target_time}.pth")
    )
    torch.save(
        output_surface, os.path.join(output_path, f"output_surface_{target_time}.pth")
    )


def train(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Union[
        torch.optim.lr_scheduler.MultiStepLR, torch.optim.lr_scheduler.ReduceLROnPlateau
    ],
    res_path: str,
    writer: SummaryWriter,
    logger: logging.Logger,
    start_epoch: int,
    rank: int = 0,
    device: Union[torch.device, None] = None,
    use_windpark_mask: bool = False,
) -> nn.Module:
    """
    Train the model with validation, checkpointing, and early stopping.

    Performs training over multiple epochs, validates at intervals, saves checkpoints,
    and implements early stopping (5 epochs without improvement). Synchronizes across
    ranks for distributed training using DDP.

    Parameters
    ----------
    model : nn.Module
        Model to train (should be wrapped with DDP if distributed).
    train_loader : torch.utils.data.DataLoader
        Training dataset DataLoader.
    val_loader : torch.utils.data.DataLoader
        Validation dataset DataLoader.
    optimizer : torch.optim.Optimizer
        Optimizer for parameter updates.
    lr_scheduler : Union[torch.optim.lr_scheduler.MultiStepLR, torch.optim.lr_scheduler.ReduceLROnPlateau]
        Learning rate scheduler. Supports MultiStepLR or ReduceLROnPlateau.
    res_path : str
        Directory path for saving checkpoints and logs.
    writer : SummaryWriter
        TensorBoard writer for metrics logging (rank 0 only).
    logger : logging.Logger
        Logger for training progress (rank 0 only).
    start_epoch : int
        Starting epoch number (for resumption).
    rank : int, optional
        Process rank in distributed training. Default is 0.
    device : Union[torch.device, None], optional
        Device for training. Default is None.
    use_windpark_mask : bool, optional
        If True, uses wind park availability masks from dataset. Default is False.

    Returns
    -------
    nn.Module
        Best model (lowest validation loss) as deep copy.

    Notes
    -----
    Early stopping triggers after 5 epochs without validation improvement.
    Checkpoints saved at intervals (cfg.PG.TRAIN.SAVE_INTERVAL) and after each epoch (last).
    Validation runs at intervals (cfg.PG.VAL.INTERVAL).
    """
    criterion = nn.L1Loss(reduction="none")

    epochs = cfg.PG.TRAIN.EPOCHS
    best_loss = float("inf")
    epochs_since_last_improvement = 0
    best_model = model
    aux_constants = utils_data.loadAllConstants(device=device)

    # Termination flag to signal early stopping
    early_stop_flag = torch.tensor(
        [0], dtype=torch.int, device=device
    )  # 0 means continue, 1 means stop

    for i in range(start_epoch, epochs + 1):
        if early_stop_flag.item() == 1:
            break  # If early stop flag is set, break out of the loop
        epoch_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            aux_constants,
            logger,
            rank,
            device,
            i,
            use_windpark_mask,
        )

        if rank == 0 and i % cfg.PG.TRAIN.SAVE_INTERVAL == 0:
            save_model_checkpoint(model, optimizer, lr_scheduler, res_path, i)

        # Save the last model checkpoint
        if rank == 0:
            save_model_checkpoint(
                model, optimizer, lr_scheduler, res_path, i, type="last"
            )

        if i % cfg.PG.VAL.INTERVAL == 0:
            val_loss, best_model, epochs_since_last_improvement = validate(
                model,
                optimizer,
                lr_scheduler,
                val_loader,
                criterion,
                aux_constants,
                writer,
                logger,
                res_path,
                best_loss,
                epoch_loss,
                best_model,
                epochs_since_last_improvement,
                rank,
                device,
                i,
                use_windpark_mask,
            )

            # Set best loss
            if val_loss < best_loss:
                best_loss = val_loss

            # Set early stop flag
            if rank == 0 and epochs_since_last_improvement >= 5:
                logger.info(
                    f"No improvement in validation loss for {epochs_since_last_improvement} epochs, terminating training."
                )
                early_stop_flag[0] = 1  # Set the early stop flag

        if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            lr_scheduler.step(val_loss)
        else:
            lr_scheduler.step()
        print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
        # Broadcast early stop flag from rank 0 to all other ranks
        dist.broadcast(early_stop_flag, src=0)

        # Synchronize all ranks
        dist.barrier()

    return best_model


def train_one_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    aux_constants: Dict[str, torch.Tensor],
    logger: logging.Logger,
    rank: int,
    device: Union[torch.device, None],
    epoch: int,
    use_windpark_mask: bool = False,
) -> float:
    """
    Train the model for one epoch with distributed training support.

    Processes all batches, computes masked loss, scales gradients for DDP compatibility,
    and aggregates epoch statistics across ranks. Handles both standard and windpark
    dataset formats.

    Parameters
    ----------
    model : nn.Module
        Model to train (wrapped with DDP if distributed).
    train_loader : torch.utils.data.DataLoader
        Training DataLoader.
    optimizer : torch.optim.Optimizer
        Optimizer for parameter updates.
    criterion : nn.Module
        Loss function (should use reduction="none").
    aux_constants : Dict[str, torch.Tensor]
        Model constants: weather_statistics, constant_maps, const_h.
    logger : logging.Logger
        Logger instance (rank 0 only).
    rank : int
        Process rank in distributed training.
    device : Union[torch.device, None]
        Device for training.
    epoch : int
        Current epoch number.
    use_windpark_mask : bool, optional
        If True, expects dataset with 9 elements (includes masks). Default is False.

    Returns
    -------
    float
        Global average loss across all ranks and batches.

    Notes
    -----
    In distributed mode, loss is scaled by (n_local / n_avg) to ensure DDP's gradient
    averaging equals the global masked mean. Gradients are clipped to norm 1.0.
    """
    world_size = dist.get_world_size()
    # Load lsm and calculate loss
    lsm_expanded = load_land_sea_mask(device)
    print(f"Starting epoch {epoch}/{cfg.PG.TRAIN.EPOCHS}")

    epoch_numerator = torch.tensor(0.0, device=device)  # sum of masked losses
    epoch_denominator = torch.tensor(0, device=device, dtype=torch.long)
    for batch_idx, train_data in enumerate(train_loader):
        # Handle both regular and windpark dataset formats
        if use_windpark_mask and len(train_data) == 9:
            (
                input,
                input_surface,
                input_power,
                target_power,
                target_upper,
                target_surface,
                periods,
                input_mask,
                target_mask,
            ) = train_data
            target_mask = target_mask.to(device)
        else:
            (
                input,
                input_surface,
                input_power,
                target_power,
                target_upper,
                target_surface,
                periods,
            ) = train_data
            target_mask = None

        input, input_surface, target_power = (
            input.to(device),
            input_surface.to(device),
            target_power.to(device),
        )
        print(f"(T) rank {rank} Processing batch {batch_idx + 1}/{len(train_loader)}")

        # Model inference
        output_power = model_inference_power(model, input, input_surface, aux_constants)
        loss = calculate_loss(
            output_power, target_power, criterion, lsm_expanded, target_mask
        )
        amount_of_datapoints_per_rank = torch.tensor(
            (
                target_mask.sum().item()
                if target_mask is not None
                else lsm_expanded.sum().item()
            ),
            device=device,
            dtype=torch.long,
        )
        if world_size > 1:
            n_local = torch.as_tensor(
                amount_of_datapoints_per_rank, device=loss.device, dtype=torch.long
            )
            n_total = n_local.clone()
            dist.all_reduce(n_total, op=dist.ReduceOp.SUM)  # N = sum_i n_i
            n_avg = (n_total.float() / world_size).clamp(
                min=1
            )  # average count per rank
            # Scale so DDP's avg of per-rank grads equals grad of global masked mean
            scaled_loss = loss * (n_local.float() / n_avg)
        else:
            scaled_loss = loss
            n_local = amount_of_datapoints_per_rank
        # Backpropagation
        # new line after print so ranks don't print in the same line
        print(f"Rank {rank} Loss: {loss.item()}, scaled loss: {scaled_loss.item()}")
        epoch_numerator += loss.detach() * n_local.to(
            torch.float32
        )  # summes up the loss for each rank
        epoch_denominator += n_local  # summes up the number of datapoints for each rank

        optimizer.zero_grad()
        model.train()
        scaled_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )

        optimizer.step()

    if world_size > 1:
        dist.all_reduce(epoch_numerator, op=dist.ReduceOp.SUM)
        dist.all_reduce(epoch_denominator, op=dist.ReduceOp.SUM)

    global_epoch_mean = (epoch_numerator / epoch_denominator.clamp(min=1)).item()

    if rank == 0:
        print(
            f"Rank {rank} Epoch {epoch} finished with global epoch mean: {global_epoch_mean:.4f} \n"
        )
        logger.info("Epoch {} : {:.3f}".format(epoch, global_epoch_mean))
    if target_mask is not None:
        if rank == 0:
            print(f"Amount of datapoints used for loss calculation:")
        print(
            f"Rank {rank}: {amount_of_datapoints_per_rank.item()}"
        )  # print this on each rank
    return global_epoch_mean


def save_model_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Union[
        torch.optim.lr_scheduler.ReduceLROnPlateau, torch.optim.lr_scheduler.MultiStepLR
    ],
    res_path: str,
    epoch: int,
    type: str = "train",
) -> None:
    """
    Save model checkpoint with optimizer and scheduler states.

    Parameters
    ----------
    model : nn.Module
        Model to save (should be DDP-wrapped, uses model.module.state_dict()).
    optimizer : torch.optim.Optimizer
        Optimizer state to save.
    lr_scheduler : Union[torch.optim.lr_scheduler.ReduceLROnPlateau, torch.optim.lr_scheduler.MultiStepLR]
        Learning rate scheduler state to save.
    res_path : str
        Directory path (creates "models" subdirectory).
    epoch : int
        Current epoch number (saved in checkpoint).
    type : str, optional
        Checkpoint type determining filename:
        - "train": `train_{epoch}.pth`
        - "best": `best_checkpoint.pth` (overwrites previous)
        - "last": `last.pth` (overwrites previous)
        Default is "train".

    Returns
    -------
    None
        Checkpoint saved to `{res_path}/models/{filename}.pth`.
    """
    model_save_path = os.path.join(res_path, "models")
    utils.mkdirs(model_save_path)
    save_file = {
        "model": model.module.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "epoch": epoch,
    }
    # Use different file name for best model so the last one will be overwritten
    if type == "best":
        file_name = "best_checkpoint.pth"
    elif type == "train":
        file_name = "train_{}.pth".format(epoch)
    elif type == "last":
        file_name = "last.pth"
    torch.save(save_file, os.path.join(model_save_path, file_name))
    print(f"Model saved at epoch {epoch}: {file_name}")


def validate(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Union[
        torch.optim.lr_scheduler.ReduceLROnPlateau, torch.optim.lr_scheduler.MultiStepLR
    ],
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    aux_constants: Dict[str, torch.Tensor],
    writer: SummaryWriter,
    logger: logging.Logger,
    res_path: str,
    best_loss: float,
    epoch_loss: float,
    best_model: nn.Module,
    epochs_since_last_improvement: int,
    rank: int,
    device: Union[torch.device, None],
    epoch: int,
    use_windpark_mask: bool = False,
) -> Tuple[float, nn.Module, int]:
    """
    Validate model and update best model if validation loss improves.

    Computes validation loss across all batches, aggregates across ranks in distributed
    mode, logs metrics, generates visualizations, and saves best model checkpoint.

    Parameters
    ----------
    model : nn.Module
        Model to validate (wrapped with DDP if distributed).
    optimizer : torch.optim.Optimizer
        Optimizer (used for checkpoint saving).
    lr_scheduler : Union[torch.optim.lr_scheduler.ReduceLROnPlateau, torch.optim.lr_scheduler.MultiStepLR]
        Learning rate scheduler (used for checkpoint saving).
    val_loader : torch.utils.data.DataLoader
        Validation DataLoader.
    criterion : nn.Module
        Loss function (should use reduction="none").
    aux_constants : Dict[str, torch.Tensor]
        Model constants for inference.
    writer : SummaryWriter
        TensorBoard writer (rank 0 only).
    logger : logging.Logger
        Logger instance (rank 0 only).
    res_path : str
        Directory path for saving checkpoints and visualizations.
    best_loss : float
        Best validation loss seen so far.
    epoch_loss : float
        Training loss for current epoch (for logging).
    best_model : nn.Module
        Best model copy (updated if validation improves).
    epochs_since_last_improvement : int
        Counter for early stopping (incremented if no improvement).
    rank : int
        Process rank in distributed training.
    device : Union[torch.device, None]
        Device for validation.
    epoch : int
        Current epoch number.
    use_windpark_mask : bool, optional
        If True, expects dataset with 9 elements (includes masks). Default is False.

    Returns
    -------
    Tuple[float, nn.Module, int]
        (validation_loss, best_model, epochs_since_last_improvement)
        - validation_loss: Current epoch validation loss.
        - best_model: Best model copy (updated if improved).
        - epochs_since_last_improvement: Updated counter.

    Notes
    -----
    Best model is saved as both checkpoint dict and full model object (best_model.pth).
    Visualizations are generated only on rank 0.
    """

    print(f"Starting validation at epoch {epoch}")
    lsm_expanded = load_land_sea_mask(device)

    with torch.no_grad():
        model.eval()
        world_size = dist.get_world_size()
        val_numerator = torch.tensor(0.0, device=device)
        val_denominator = torch.tensor(0, device=device, dtype=torch.long)
        for batch_idx, val_data in enumerate(val_loader, 0):
            # Handle both regular and windpark dataset formats
            if use_windpark_mask and len(val_data) == 9:
                (
                    input_upper_val,
                    input_surface_val,
                    input_power_val,
                    target_power_val,
                    target_upper_val,
                    target_surface_val,
                    periods_val,
                    input_mask_val,
                    target_mask_val,
                ) = val_data
                target_mask_val = target_mask_val.to(device)
            else:
                (
                    input_upper_val,
                    input_surface_val,
                    input_power_val,
                    target_power_val,
                    target_upper_val,
                    target_surface_val,
                    periods_val,
                ) = val_data
                target_mask_val = None

            input_upper_val, input_surface_val, target_power_val = (
                input_upper_val.to(device),
                input_surface_val.to(device),
                target_power_val.to(device),
            )
            output_power_val = model_inference_power(
                model, input_upper_val, input_surface_val, aux_constants
            )
            loss = calculate_loss(
                output_power_val,
                target_power_val,
                criterion,
                lsm_expanded,
                target_mask_val,
            )
            print(f"Rank {rank} Loss: {loss.item()}")
            n_local = torch.tensor(
                (
                    target_mask_val.sum().item()
                    if target_mask_val is not None
                    else lsm_expanded.sum().item()
                ),
                device=device,
                dtype=torch.long,
            )
            val_numerator += loss.detach() * n_local.to(torch.float32)
            val_denominator += n_local

        if world_size > 1:
            dist.all_reduce(val_numerator, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_denominator, op=dist.ReduceOp.SUM)

        val_loss = (val_numerator / val_denominator.clamp(min=1)).item()
        if rank == 0:
            writer.add_scalars("Loss", {"train": epoch_loss, "val": val_loss}, epoch)
            logger.info("Validate at Epoch {} : {:.3f}".format(epoch, val_loss))
            png_path = os.path.join(res_path, "png_training")
            utils.mkdirs(png_path)
            visualize(
                output_power_val,
                target_power_val,
                input_surface_val,
                input_upper_val,
                target_surface_val,
                target_upper_val,
                periods_val[1][0],
                png_path,
                epoch=epoch,
                use_windpark_mask=use_windpark_mask,
            )

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.module)
            # Save both a deepcopy and statedict of the best model (deepcopy is for testing, statedict for re-using model)
            if rank == 0:
                save_model_checkpoint(
                    model, optimizer, lr_scheduler, res_path, epoch, type="best"
                )
                torch.save(
                    best_model, os.path.join(res_path, "models", "best_model.pth")
                )
                logger.info(
                    f"New best model saved at epoch {epoch} with validation loss: {val_loss:.4f}"
                )
            epochs_since_last_improvement = 0
        else:
            epochs_since_last_improvement += 1

    return val_loss, best_model, epochs_since_last_improvement
