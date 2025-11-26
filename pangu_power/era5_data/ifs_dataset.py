"""
Dataset class for loading IFS (ECMWF) ensemble forecast data with power generation targets.

This dataset loads IFS ensemble forecast files (pressure-level and surface variables)
and aligns them with power generation data for probabilistic forecasting tasks.
It handles ensemble members, temporal alignment, and spatial reindexing.
"""

from typing import Tuple
from torch.utils.data import Dataset
import xarray as xr
import numpy as np
import torch
import glob, os
import pandas as pd


class IFS_Dataset(Dataset):
    """
    PyTorch Dataset for IFS ensemble weather forecasts with power generation data.

    This dataset loads IFS (ECMWF) ensemble forecast files containing multiple ensemble
    members and aligns them with power generation data. Each sample corresponds to one
    forecast day and includes all ensemble input members and the target power generation for that day.

    The dataset assumes pressure levels are in descending order (surface to top).
    Files are expected to be named with patterns: `fc_pf_*_pl.nc` (pressure-level)
    and `fc_pf_*_sfc.nc` (surface).
    """

    def __init__(
        self,
        ifs_path: str,
        upper_vars: list[str],
        surface_vars: list[str],
        filepath_power: str,
        horizon: int,
        device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ),
        ensemble_size: int = 50,
    ) -> None:
        """
        Initialize the IFS_Dataset.

        Loads file paths for IFS forecast files, extracts coordinate information,
        and loads power generation data. Each file corresponds to one forecast day
        containing multiple ensemble members.

        Parameters
        ----------
        ifs_path : str
            Directory path containing IFS forecast NetCDF files.
            Expected files: `fc_pf_*_pl.nc` (pressure-level) and `fc_pf_*_sfc.nc` (surface).
        upper_vars : list[str]
            List of upper-level variable names to extract from pressure-level files
            (e.g., ['z', 'q', 't', 'u', 'v']).
        surface_vars : list[str]
            List of surface variable names to extract from surface files
            (e.g., ['msl', 'u10', 'v10', 't2m']).
        filepath_power : str
            Path to power generation zarr dataset file.
        horizon : int
            Forecast horizon in hours. Determines the time difference between input
            and target power generation.
        device : torch.device, optional
            Device for tensor operations. Defaults to CUDA if available, else CPU.
        ensemble_size : int, optional
            Number of ensemble members per forecast file. Default is 50. 50 is the maximum number of ensemble members available.

        Notes
        -----
        The dataset assumes that pressure-level and surface files are paired
        (same number of files) and that each file contains data for one forecast day
        with multiple ensemble members. Power data longitude is adjusted to [0, 360)
        range for compatibility with IFS coordinates.
        """

    def __init__(
        self,
        ifs_path: str,
        upper_vars: list[str],
        surface_vars: list[str],
        filepath_power: str,
        horizon: int,
        device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ),
        ensemble_size: int = 50,
    ) -> None:
        # load all files
        self.pl_files = sorted(glob.glob(os.path.join(ifs_path, "fc_pf_*_pl.nc")))
        self.sfc_files = sorted(glob.glob(os.path.join(ifs_path, "fc_pf_*_sfc.nc")))
        assert len(self.pl_files) == len(self.sfc_files), "PL/SFC not equal length!"
        self.upper_vars = upper_vars
        self.sfc_dataset = xr.open_dataset(self.sfc_files[0])
        self.pl_dataset = xr.open_dataset(self.pl_files[0])
        self.lat = self.sfc_dataset["lat"].values
        self.lon = self.sfc_dataset["lon"].values
        self.surface_vars = surface_vars
        self.device = device
        self.horizon = horizon
        self.power = self._load_power_data(filepath_power)
        self.E = ensemble_size

    def __len__(self) -> int:
        """
        Return the number of samples (forecast days) in the dataset.

        Returns
        -------
        int
            Number of forecast day files. Each file contains `ensemble_size` members.
        """
        return len(self.pl_files)

    def __getitem__(self, idx: int) -> Tuple:
        """
        Retrieve a single forecast day sample with all ensemble members.

        Loads the idx-th forecast day file and returns weather forecasts and power
        generation data for both input and target times (separated by `horizon` hours).

        Parameters
        ----------
        idx : int
            Index of the forecast day file to load (0-based).

        Returns
        -------
        Tuple containing 7 elements:
            upper_np : np.ndarray
                Upper-level weather forecasts for all ensemble members at input time,
                shape (E, n_vars, plev, lat, lon) where E=ensemble_size, n_vars=len(upper_vars),
                plev=13 pressure levels.
            surface_np : np.ndarray
                Surface weather forecasts for all ensemble members at input time,
                shape (E, n_surf, lat, lon) where n_surf=len(surface_vars).
            input_power : np.ndarray
                Power generation capacity factors at input time, shape (1, lat, lon).
                Values are reindexed to match IFS grid and missing values filled with 0.
            target_power : np.ndarray
                Power generation capacity factors at target time (input_time + horizon),
                shape (1, lat, lon).
            upper_np_copy : np.ndarray
                Copy of upper_np, shape (E, n_vars, plev, lat, lon).
                Provided for potential in-place modifications without affecting original.
            surface_np_copy : np.ndarray
                Copy of surface_np, shape (E, n_surf, lat, lon).
            periods : Tuple[str, str]
                (start_time_str, end_time_str) formatted as "YYYYMMDDHH" strings.

        Notes
        -----
        Assumes pressure levels are in descending order (surface to top). If ascending,
        reverse the order similar to EnergyDataset. Files currently exist only for 2022
        which matches available power data coverage.
        """
        # Open forecast files for the specified day (lazy loading - metadata only)
        upper_dataset = xr.open_dataset(self.pl_files[idx])
        surface_dataset = xr.open_dataset(self.sfc_files[idx])

        # Extract time coordinates (time dimension contains E equal entries - use first)
        start_time = upper_dataset.time.values[0]
        start_time = pd.to_datetime(start_time)
        end_time = start_time + pd.Timedelta(hours=self.horizon)
        start_time_str = start_time.strftime("%Y%m%d%H")
        end_time_str = end_time.strftime("%Y%m%d%H")

        # Extract upper-level variables: each has shape (member, plev, lat, lon)
        upper_arrs = [upper_dataset[var].values for var in self.upper_vars]
        # Stack along variable dimension: (member, n_vars, plev, lat, lon)
        upper_np = np.stack(upper_arrs, axis=1)

        # Extract surface variables: each has shape (member, lat, lon)
        surface_arrs = [surface_dataset[var].values for var in self.surface_vars]
        # Stack along variable dimension: (member, n_surf, lat, lon)
        surface_np = np.stack(surface_arrs, axis=1)

        # Get power generation data and reindex to match IFS grid coordinates
        # Reindexing ensures spatial alignment between power data and IFS forecasts
        input_dataset_power = self.power.sel(time=start_time)
        input_dataset_power = input_dataset_power.reindex(
            longitude=surface_dataset["lon"].values,
            latitude=surface_dataset["lat"].values,
            method=None,
        )
        input_dataset_power = input_dataset_power.fillna(0)

        target_dataset_power = self.power.sel(time=end_time)
        target_dataset_power = target_dataset_power.reindex(
            longitude=surface_dataset["lon"].values,
            latitude=surface_dataset["lat"].values,
            method=None,
        )
        target_dataset_power = target_dataset_power.fillna(0)

        input_power = self._xr_power_to_numpy(input_dataset_power)
        target_power = self._xr_power_to_numpy(target_dataset_power)

        upper_np_copy = upper_np.copy()
        surface_np_copy = surface_np.copy()
        return (
            upper_np,  # [E, n_vars,plev,lat,lon]
            surface_np,  # [E, n_surf,lat,lon]
            input_power,  # [1,lat,lon]
            target_power,  # [1,lat,lon]
            upper_np_copy,  # [E, n_vars,plev,lat,lon]
            surface_np_copy,  # [E, n_surf,lat,lon]
            (start_time_str, end_time_str),
        )

    @staticmethod
    def _xr_power_to_numpy(dataset: xr.Dataset) -> np.ndarray:
        """
        Convert power generation xarray dataset to numpy array format.

        Extracts the wind power capacity factor variable ("wofcfr") and reshapes
        it to match the expected model input format with a channel dimension.

        Parameters
        ----------
        dataset : xr.Dataset
            Power dataset containing "wofcfr" variable with shape (lat, lon).

        Returns
        -------
        np.ndarray
            Power capacity factors as numpy array with shape (1, 721, 1440).
            Data type is float32. The first dimension represents the channel/variable
            dimension for consistency with model input format.
        """
        power = dataset["wofcfr"].values.astype(np.float32)
        power = power[np.newaxis, ...]
        assert power.shape == (1, 721, 1440)

        return power

    @staticmethod
    def _load_power_data(filepath: str) -> xr.Dataset:
        """
        Load and preprocess power generation data from a Zarr dataset.

        Reads the power dataset and adjusts longitude coordinates from [-180, 180]
        or partial ranges (e.g., -22 to 45.5) to the [0, 360) range used by IFS
        and ERA5 data. The dataset is then sorted by longitude for consistent indexing.

        Parameters
        ----------
        filepath : str
            Path to the power generation zarr dataset file.

        Returns
        -------
        xr.Dataset
            Loaded power dataset with longitude coordinates adjusted to [0, 360) range
            and sorted by longitude. Contains "wofcfr" variable with capacity factors.

        Notes
        -----
        The longitude adjustment is necessary because power data may use different
        coordinate conventions than IFS/ERA5 data, making direct merging impossible
        without this transformation.
        """
        power = xr.open_dataset(filepath, engine="zarr")
        # Convert longitude to [0, 360) range using modulo operation
        power["longitude"] = power["longitude"] % 360
        power = power.sortby("longitude")
        return power
