import os
from datetime import datetime
import warnings
import logging
import torch
from torch import nn
from typing import Dict, Tuple

from ..era5_data import utils, utils_data, score
from ..models.train_power import (
    model_inference_power,
    model_inference_pangu,
    baseline_inference,
    load_land_sea_mask,
    visualize,
)
from ..models.baseline_formula import BaselineFormula


warnings.filterwarnings(
    "ignore",
    message="None of the inputs have requires_grad=True. Gradients will be None",
)

warnings.filterwarnings(
    "ignore",
    message="Attempting to use hipBLASLt on an unsupported architecture! Overriding blas backend to hipblas",
)


def calculate_scores(
    output_power: torch.Tensor,
    target_power: torch.Tensor,
    lsm_expanded: torch.Tensor,
    mean_power_per_grid_point: torch.Tensor,
    target_time: str,
    windpark_mask: torch.Tensor = None,
) -> Tuple[str, Dict[str, float]]:
    """
    Calculates RMSE, MAE, and ACC scores for power predictions.

    Parameters
    ----------
    output_power : torch.Tensor
        The predicted power output.
    target_power : torch.Tensor
        The actual power output.
    lsm_expanded : torch.Tensor
        The land-sea mask.
    mean_power_per_grid_point : torch.Tensor
        The mean power per grid point.
    target_time : str
        The target time for the prediction.
    windpark_mask : torch.Tensor
        The windpark availability mask, is 1 if the grid point is available for a windpark at the target time, 0 otherwise.
        If None, no windpark mask is used - e.g. for synthetic data

    Returns
    -------
    Tuple[str, Dict[str, float]]
        The target time and a dictionary containing the RMSE, MAE, and ACC scores.
    """
    scores = {}

    # Create combined mask
    if windpark_mask is not None:
        # Combine land-sea mask with windpark availability mask
        combined_mask = (lsm_expanded.squeeze() == 1) & (windpark_mask.squeeze() > 0)
    else:
        combined_mask = lsm_expanded.squeeze() == 1

    # Mask outputs and targets
    output_power_masked = output_power[combined_mask]
    target_power_masked = target_power[combined_mask]

    # RMSE
    scores["rmse"] = (
        (score.rmse(output_power_masked, target_power_masked)).detach().cpu().numpy()
    )

    # Mean absolute error (MAE)
    scores["mae"] = (
        (score.mae(output_power_masked, target_power_masked)).detach().cpu().numpy()
    )

    # Calculate power anomalies
    output_power_anomaly = output_power - mean_power_per_grid_point
    target_power_anomaly = target_power - mean_power_per_grid_point

    # Mask anomalies
    output_power_anomaly_masked = output_power_anomaly.squeeze(0)[combined_mask]
    target_power_anomaly_masked = target_power_anomaly.squeeze(0)[combined_mask]

    # ACC
    scores["acc"] = (
        (
            score.weighted_acc(
                output_power_anomaly_masked.detach().cpu(),
                target_power_anomaly_masked.detach().cpu(),
                weighted=False,
            )
        )
        .detach()
        .cpu()
        .numpy()
    )

    return target_time, scores


def test(
    test_loader: torch.utils.data.DataLoader,
    model: nn.Module,
    device: torch.device,
    res_path: str,
    logger: logging.Logger,
    use_windpark_mask: bool = False,
) -> None:
    """
    Test the model on the test dataset and calculate RMSE, MAE, and ACC scores.

    Parameters
    ----------
    test_loader : torch.utils.data.DataLoader
        DataLoader for the test dataset.
    model : nn.Module
        The neural network model to be tested.
    device : torch.device
        Device to run the testing on.
    res_path : str
        Path to save the results and visualizations.
    logger : logging.Logger
        Logger for logging test information.
    use_windpark_mask : bool
        Whether to use wind park mask from dataset.

    Returns
    -------
    None
    """
    rmse_power = dict()
    mae_power = dict()
    acc_power = dict()

    aux_constants = utils_data.loadAllConstants(device=device)

    for id, data in enumerate(test_loader, 0):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] predict on {id}")

        # Handle both regular and windpark dataset formats
        if use_windpark_mask and len(data) == 9:
            (
                input_upper_test,
                input_surface_test,
                input_power_test,
                target_power_test,
                target_upper_test,
                target_surface_test,
                periods_test,
                input_mask_test,
                target_mask_test,
            ) = data
            target_mask_test = target_mask_test.to(device)
        else:
            (
                input_upper_test,
                input_surface_test,
                input_power_test,
                target_power_test,
                target_upper_test,
                target_surface_test,
                periods_test,
            ) = data
            target_mask_test = None

        input_upper_test, input_surface_test, target_power_test = (
            input_upper_test.to(device),
            input_surface_test.to(device),
            target_power_test.to(device),
        )
        model.eval()

        # Inference
        output_power_test = model_inference_power(
            model, input_upper_test, input_surface_test, aux_constants
        )

        # Apply lsm
        lsm_expanded = load_land_sea_mask(output_power_test.device, fill_value=0)
        output_power_test = output_power_test * lsm_expanded

        # Visualize
        target_time = periods_test[1][0]
        png_path = os.path.join(res_path, "png")
        utils.mkdirs(png_path)
        visualize(
            output_power_test,
            target_power_test,
            input_surface_test,
            input_upper_test,
            target_surface_test,
            target_upper_test,
            target_time,
            png_path,
            use_windpark_mask=use_windpark_mask,
        )

        # Compute test scores
        output_power_test = output_power_test.squeeze()
        target_power_test = target_power_test.squeeze()
        mean_power_per_grid_point = utils_data.loadMeanPower(output_power_test.device)

        # Calculate scores using the helper function
        target_time, scores = calculate_scores(
            output_power_test,
            target_power_test,
            lsm_expanded,
            mean_power_per_grid_point,
            target_time,
            target_mask_test.squeeze() if target_mask_test is not None else None,
        )

        # Update score dictionaries
        rmse_power[target_time] = scores["rmse"]
        mae_power[target_time] = scores["mae"]
        acc_power[target_time] = scores["acc"]

    # Save scores to csv
    csv_path = os.path.join(res_path, "csv")
    utils.mkdirs(csv_path)
    utils.save_error_power(csv_path, rmse_power, "rmse")
    utils.save_error_power(csv_path, mae_power, "mae")
    utils.save_error_power(csv_path, acc_power, "acc")

    # Print mean scores
    logger.info(f"{res_path.split('/')[-2]} model scores:")
    logger.info(f"RMSE: {(sum(rmse_power.values()) / len(rmse_power)):.4f}")
    logger.info(f"MAE: {(sum(mae_power.values()) / len(mae_power)):.4f}")
    logger.info(f"ACC: {(sum(acc_power.values()) / len(acc_power)):.4f}")


def test_baseline(
    test_loader: torch.utils.data.DataLoader,
    pangu_model: nn.Module,
    device: torch.device,
    res_path: str,
    baseline_type: str,
) -> None:
    """
    Test the baseline model on the test dataset and calculate RMSE, MAE, and ACC scores.

    Parameters
    ----------
    test_loader : torch.utils.data.DataLoader
        DataLoader for the test dataset.
    pangu_model : nn.Module
        The Pangu model used for generating baseline predictions.
    device : torch.device
        Device to run the testing on.
    res_path : str
        Path to save the results and visualizations.
    baseline_type : str
        The type of baseline to use ("persistence", "mean", or "formula").

    Returns
    -------
    None
    """
    rmse_power = dict()
    mae_power = dict()
    acc_power = dict()

    baseline_formula = BaselineFormula(device).to(device)

    for id, data in enumerate(test_loader, 0):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] predict on {id}")
        (
            input_test,
            input_surface_test,
            input_power_test,
            target_power_test,
            target_upper_test,
            target_surface_test,
            periods_test,
        ) = data

        input_test, input_power_test, input_surface_test, target_power_test = (
            input_test.to(device),
            input_power_test.to(device),
            input_surface_test.to(device),
            target_power_test.to(device),
        )

        # Inference
        mean_power = utils_data.loadMeanPower(device)

        # Pangu forecasts output is required for formula baseline, therefore we need to run the model
        if baseline_type == "formula":
            pangu_model.eval()
            # Inference
            aux_constants = utils_data.loadAllConstants(device=device)
            output_weather_upper, output_weather_surface = model_inference_pangu(
                pangu_model, input_test, input_surface_test, aux_constants
            )

            # Inference
            output_power_test = baseline_inference(
                input_power_test,
                mean_power,
                output_weather_upper,
                output_weather_surface,
                baseline_formula,
                baseline_type,
            )
        else:
            output_power_test = baseline_inference(
                input_power_test, mean_power, type=baseline_type
            )

        # Apply lsm
        lsm_expanded = load_land_sea_mask(output_power_test.device, fill_value=0)
        output_power_test = output_power_test * lsm_expanded

        # Visualize
        target_time = periods_test[1][0]
        png_path = os.path.join(res_path, "png")

        # This can be used to pre-generate pangu outputs, which are required for some visualizations
        # save_output_pth(output_weather_upper, output_weather_surface, target_time, res_path)

        # If the above is uncommented, the visualization must be commented out
        utils.mkdirs(png_path)
        visualize(
            output_power_test,
            target_power_test,
            input_surface_test,
            input_test,
            target_surface_test,
            target_upper_test,
            target_time,
            png_path,
            input_power=input_power_test,
        )

        # Compute test scores
        output_power_test = output_power_test.squeeze()
        target_power_test = target_power_test.squeeze()
        mean_power_per_grid_point = utils_data.loadMeanPower(output_power_test.device)

        # Calculate scores using the helper function
        target_time, scores = calculate_scores(
            output_power_test,
            target_power_test,
            lsm_expanded,
            mean_power_per_grid_point,
            target_time,
            None,  # No windpark mask for baseline testing
        )

        # Update score dictionaries
        rmse_power[target_time] = scores["rmse"]
        mae_power[target_time] = scores["mae"]
        acc_power[target_time] = scores["acc"]

    # Save scores to csv
    csv_path = os.path.join(res_path, "csv")
    utils.mkdirs(csv_path)
    utils.save_error_power(csv_path, rmse_power, "rmse")
    utils.save_error_power(csv_path, mae_power, "mae")
    utils.save_error_power(csv_path, acc_power, "acc")
