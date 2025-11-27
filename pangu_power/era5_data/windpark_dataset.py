"""
Dataset class for Wind Power Forecasting using ERA5 Weather Data.

This dataset aligns ERA5 weather data (upper-level and surface variables) with
historical wind park generation records. It handles the temporal synchronization
and spatial mapping of sparse wind park locations onto the ERA5 grid.

Key Features:
- Loads ERA5 weather data (zarr format) and wind park generation data.
- Filters valid wind parks and time intersections between datasets.
- Maps wind park locations to the nearest ERA5 grid points.
- Normalizes generation data by nominal capacity to produce capacity factors [0, 1].
- Aggregates multiple wind parks falling into the same grid cell.
- Provides data samples consisting of input/target weather states and power generation.
"""

from typing import List, Tuple, Optional, Dict
import xarray as xr
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from datetime import datetime, timedelta
import warnings
from pangu_power.era5_data.config import cfg


class WindParkDataset(Dataset):
    """
    PyTorch Dataset for wind power forecasting with ERA5 weather data.

    This dataset provides synchronized pairs of ERA5 weather conditions and wind park
    generation data for training and evaluation. It handles temporal alignment, spatial
    mapping of wind parks to the ERA5 grid, and data normalization.
    """

    def __init__(
        self,
        filepath_era5: str,
        filepath_windpark: str,
        startDate: str = "20150101",
        endDate: str = "20200920",
        freq: str = "24h",
        horizon: int = 24,
        seed: int = 1234,
    ) -> None:
        """
        Initialize the WindParkDataset.

        Loads and prepares ERA5 weather data and wind park generation data, filters
        valid time intersections, and sets up spatial mappings between wind parks
        and the ERA5 grid.

        Parameters
        ----------
        filepath_era5 : str
            Path to ERA5 weather data zarr file containing upper-level and surface variables.
        filepath_windpark : str
            Path to wind park generation zarr file with generation_MW, latitude, longitude,
            nominal_capacity_MW, and resource_mRID variables.
        startDate : str, optional
            Start date for dataset in format YYYYMMDD. Default is "20150101".
        endDate : str, optional
            End date for dataset in format YYYYMMDD. Default is "20200920".
        freq : str, optional
            Sampling frequency for time points (e.g., '6h', '12h', '24h').
            Default is "24h".
        horizon : int, optional
            Forecast horizon in hours. Determines the time difference between input
            and target samples. Default is 24.
        seed : int, optional
            Random seed for reproducibility. Default is 1234.

        Raises
        ------
        RuntimeError
            If no valid time intersections are found between the datasets for the
            specified date range and horizon.
        """
        self.horizon = horizon
        np.random.seed(seed)

        # Load ERA5 data
        self.era5_upper, self.era5_surface = self._load_era5_data(filepath_era5)

        # Load wind park data
        windparks_to_exclude = cfg.REAL_WINDPARKS.EXCLUDE_WINDPARKS
        self.windpark_data = xr.open_zarr(filepath_windpark)
        valid_windparks = self.windpark_data.resource_mRID.values
        valid_windparks = [
            wp for wp in valid_windparks if wp not in windparks_to_exclude
        ]
        self.windpark_data = self.windpark_data.sel(resource_mRID=valid_windparks)

        # Create coordinate mapping for wind parks
        self._setup_windpark_coordinates()

        # Generate time range for dataset
        all_times = pd.date_range(start=startDate, end=endDate, freq=freq)
        # era5_times = pd.to_datetime(self.era5_surface.time.values)
        # self.windpark_times = pd.to_datetime(self.windpark_data.time.values)
        era5_times = pd.DatetimeIndex(self.era5_surface.indexes["time"])
        self.windpark_times = pd.DatetimeIndex(self.windpark_data.indexes["time"])
        # check if windparktimes have a corresponding target time (intersect with -24h timestemp)
        target_windpark_times = self.windpark_times - timedelta(hours=horizon)

        # Find valid times (present in both ERA5 and wind park data) and the targets
        valid_times = sorted(
            set(all_times)
            .intersection(era5_times)
            .intersection(self.windpark_times)
            .intersection(target_windpark_times)
        )

        # Filter for times where we can predict horizon hours ahead
        max_target_time = all_times[-1] - timedelta(hours=horizon)
        self.keys = [t for t in valid_times if t <= max_target_time]

        if len(self.keys) == 0:
            raise RuntimeError(
                f"No valid times found between {startDate}-{endDate} "
                f"with {horizon}h horizon in both datasets"
            )

        self.length = len(self.keys)
        print(f"WindParkDataset initialized with {self.length} samples")

    def _load_era5_data(self, filepath: str) -> Tuple[xr.Dataset, xr.Dataset]:
        """
        Load and split ERA5 weather data into upper-level and surface datasets.

        Opens the ERA5 zarr file and separates variables into two groups:
        - Upper-level: geopotential, humidity, temperature, and wind components at pressure levels
        - Surface: mean sea level pressure, 10m wind components, and 2m temperature

        Parameters
        ----------
        filepath : str
            Path to the ERA5 zarr file.

        Returns
        -------
        era5_upper : xr.Dataset
            Dataset containing upper-level variables (z, q, t, u, v) with pressure level dimension.
        era5_surface : xr.Dataset
            Dataset containing surface variables (msl, u10, v10, t2m) without pressure levels.

        Notes
        -----
        If loading from the legacy ERA5_PATH config, variable names are mapped from
        descriptive names (e.g., "geopotential") to short names (e.g., "z") for
        compatibility with the model.
        """
        era5_data = xr.open_zarr(filepath)

        if filepath == cfg.ERA5_PATH:
            # Variable mapping only needed for legacy ERA5_PATH format, not for ERA5_PATH_21_22_23
            # New format already uses standardized short names
            variable_mapping = {
                "geopotential": "z",
                "specific_humidity": "q",
                "temperature": "t",
                "u_component_of_wind": "u",
                "v_component_of_wind": "v",
                "mean_sea_level_pressure": "msl",
                "10m_u_component_of_wind": "u10",
                "10m_v_component_of_wind": "v10",
                "2m_temperature": "t2m",
            }
            era5_data = era5_data[list(variable_mapping.keys())].rename(
                variable_mapping
            )

        # Split into upper and surface variables
        upper_vars = ["z", "q", "t", "u", "v"]
        surface_vars = ["msl", "u10", "v10", "t2m"]
        era5_upper = era5_data[upper_vars]
        era5_surface = era5_data[surface_vars]

        return era5_upper, era5_surface

    def _setup_windpark_coordinates(self) -> None:
        """
        Create bidirectional mappings between wind parks and ERA5 grid points.

        This method:
        1. Extracts wind park locations and converts longitude from [-180, 180] to [0, 360]
           to match ERA5 coordinate system.
        2. Maps each wind park to its nearest ERA5 grid point using Euclidean distance.
        3. Creates a reverse mapping grouping all wind parks that fall into the same grid cell.

        Sets instance attributes:
        - wp_lats, wp_lons: Wind park coordinates (n_windparks,)
        - wp_ids: Wind park resource identifiers
        - wp_capacities: Nominal capacities in MW
        - wp_to_grid: Dict mapping wind park index -> (lat_idx, lon_idx) or None
        - grid_to_wps: Dict mapping (lat_idx, lon_idx) -> list of wind park indices

        Notes
        -----
        Wind parks with invalid coordinates (NaN) are mapped to None in wp_to_grid
        and excluded from grid_to_wps. Multiple wind parks can map to the same grid cell.
        """
        # Get wind park locations
        self.wp_lats = self.windpark_data.latitude.values
        # Convert longitude from [-180, 180] to [0, 360] to match ERA5 coordinate system
        wp_lons_raw = self.windpark_data.longitude.values
        self.wp_lons = xr.where(wp_lons_raw < 0, wp_lons_raw + 360, wp_lons_raw)
        self.wp_ids = self.windpark_data.resource_mRID.values
        self.wp_capacities = self.windpark_data.nominal_capacity_MW.values

        # Get ERA5 grid coordinates
        era5_lats = self.era5_surface.latitude.values
        era5_lons = self.era5_surface.longitude.values

        # Create mapping: wind park index -> nearest ERA5 grid point (lat_idx, lon_idx)
        self.wp_to_grid = {}
        for i, (lat, lon) in enumerate(zip(self.wp_lats, self.wp_lons)):
            if not np.isnan(lat) and not np.isnan(lon):
                # Find nearest ERA5 grid point using argmin on absolute differences
                lat_idx = np.argmin(np.abs(era5_lats - lat))
                lon_idx = np.argmin(np.abs(era5_lons - lon))
                self.wp_to_grid[i] = (lat_idx, lon_idx)
            else:
                self.wp_to_grid[i] = None

        # Create reverse mapping: grid point -> list of wind park indices
        # Groups wind parks that fall onto the same ERA5 grid cell
        self.grid_to_wps = {}
        for wp_idx, grid_idx in self.wp_to_grid.items():
            if grid_idx is not None:
                if grid_idx not in self.grid_to_wps:
                    self.grid_to_wps[grid_idx] = []
                self.grid_to_wps[grid_idx].append(wp_idx)

    def _get_windpark_generation(
        self, time: pd.Timestamp
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Retrieve normalized wind park generation (capacity factor) and availability mask for a specific timestamp.

        This method extracts the raw generation (MW) for all wind parks at the given time,
        normalizes it by the nominal capacity to get the capacity factor [0, 1], and
        creates a validity mask handling missing data (NaNs) or zero capacity.

        Returns
        -------
        generation : np.ndarray
            Capacity factors (normalized generation) for each wind park, shape (n_windparks,).
            Values are in range [0, 1]. Missing data is set to 0.
        mask : np.ndarray
            Binary mask indicating data availability, shape (n_windparks,).
            1 = valid data available, 0 = missing/invalid.
        """
        # Find time index
        time_idx = np.where(self.windpark_times == time)[0]

        if len(time_idx) == 0:
            # Return zeros if time not found
            return np.zeros(len(self.wp_ids)), np.zeros(len(self.wp_ids))

        time_idx = time_idx[0]

        # Get generation data
        generation = self.windpark_data.generation_MW.isel(time=time_idx).values

        # Normalize by capacity to get capacity factor (0-1)
        capacity_factors = np.zeros_like(generation)
        mask = np.zeros_like(generation)

        for i, capacity in enumerate(self.wp_capacities):
            if not np.isnan(generation[i]) and not np.isnan(capacity) and capacity > 0:
                capacity_factors[i] = generation[i] / capacity
                # Clip to [0, 1] range
                capacity_factors[i] = np.clip(capacity_factors[i], 0, 1)
                mask[i] = 1
            else:
                capacity_factors[i] = 0
                mask[i] = 0

        return capacity_factors.astype(np.float32), mask.astype(np.float32)

    def _windpark_to_grid(
        self, wp_data: np.ndarray, wp_mask: np.ndarray, onlyMasks: bool = False
    ) -> np.ndarray:
        """
        Map 1D wind park data (capacity factors or masks) onto the 2D ERA5 spatial grid.

        This method handles the spatial mapping from discrete wind park locations to the
        corresponding ERA5 grid cells. It aggregates data when multiple wind parks
        map to the same grid cell.

        Logic:
        1. Iterates over grid points that contain at least one wind park.
        2. Filters for wind parks that have valid data available at the current timestep (`wp_mask > 0`).
        3. If `onlyMasks` is True:
           - Sets the grid cell to 1.0 if any valid wind park exists there. -> just a binary mask, no capacity factors
        4. If `onlyMasks` is False:
           - Calculates the mean capacity factor of all valid wind parks in that grid cell.
           - Sets the grid cell to this average value.

        Parameters
        ----------
        wp_data : np.ndarray
            Array of wind park values (e.g., capacity factors), shape (n_windparks,).
        wp_mask : np.ndarray
            Binary availability mask for each wind park (1=valid, 0=missing), shape (n_windparks,).
        onlyMasks : bool, optional
            If True, returns a binary grid mask indicating presence of valid wind parks.
            If False, returns the aggregated capacity factors. Default is False.

        Returns
        -------
        grid_data : np.ndarray
            Grid representation of the wind park data with shape (1, n_lat, n_lon).
            - Zeros where no wind parks exist or no data is available.
            - Aggregated values (mean capacity factor or 1.0) at wind park locations.
        """
        # Get ERA5 grid dimensions
        n_lat = len(self.era5_surface.latitude)  # 721
        n_lon = len(self.era5_surface.longitude)  # 1440

        # Initialize grid with zeros
        grid_data = np.zeros((1, n_lat, n_lon), dtype=np.float32)

        # Map wind park data to grid by aggregating multiple parks on the same grid cell
        # grid_to_wps is a dict of (lat_idx, lon_idx): [wp_indices], e.g. {(144, 1426): [14, 18, 20],...}
        for (lat_idx, lon_idx), wp_indices in self.grid_to_wps.items():
            # Consider only wind parks with available data at this timestep
            valid_indices = [i for i in wp_indices if wp_mask[i] > 0]
            if not valid_indices:
                continue
            if onlyMasks == True:
                grid_data[0, lat_idx, lon_idx] = 1.0
            else:  # default to mean
                values = [wp_data[i] for i in valid_indices]
                # average capacity factor across available wind parks
                grid_data[0, lat_idx, lon_idx] = np.float32(np.mean(values))

        return grid_data

    @staticmethod
    def _xr_era5_to_numpy(
        dataset_upper: xr.Dataset, dataset_surface: xr.Dataset
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert ERA5 xarray datasets to numpy arrays in the format expected by the model.

        Extracts variables from upper-level and surface datasets, concatenates them
        along the variable dimension, and reverses the pressure level order for
        upper-level data (from ascending to descending).

        Parameters
        ----------
        dataset_upper : xr.Dataset
            Upper-level dataset containing variables: z, q, t, u, v.
            Expected shape: (pressure_levels=13, lat=721, lon=1440) per variable.
        dataset_surface : xr.Dataset
            Surface dataset containing variables: msl, u10, v10, t2m.
            Expected shape: (lat=721, lon=1440) per variable.

        Returns
        -------
        upper : np.ndarray
            Upper-level data array with shape (5, 13, 721, 1440).
            Dimensions: [variable, pressure_level, latitude, longitude].
            Variables in order: [z, q, t, u, v].
            Pressure levels are in descending order (surface to top).
        surface : np.ndarray
            Surface data array with shape (4, 721, 1440).
            Dimensions: [variable, latitude, longitude].
            Variables in order: [msl, u10, v10, t2m].

        Notes
        -----
        All data is cast to float32 for memory efficiency and model compatibility.
        The pressure level reversal ensures consistent ordering across the dataset.
        """
        # Extract upper-level variables: each has shape (13, 721, 1440)
        upper_z = dataset_upper["z"].values.astype(np.float32)
        upper_q = dataset_upper["q"].values.astype(np.float32)
        upper_t = dataset_upper["t"].values.astype(np.float32)
        upper_u = dataset_upper["u"].values.astype(np.float32)
        upper_v = dataset_upper["v"].values.astype(np.float32)

        # Concatenate along variable dimension: (5, 13, 721, 1440)
        upper = np.concatenate(
            (
                upper_z[np.newaxis, ...],
                upper_q[np.newaxis, ...],
                upper_t[np.newaxis, ...],
                upper_u[np.newaxis, ...],
                upper_v[np.newaxis, ...],
            ),
            axis=0,
        )
        assert upper.shape == (5, 13, 721, 1440)

        # Reverse pressure levels (ascending -> descending) and copy to new memory
        upper = upper[:, ::-1, :, :].copy()

        # Extract surface variables: each has shape (721, 1440)
        surface_mslp = dataset_surface["msl"].values.astype(np.float32)
        surface_u10 = dataset_surface["u10"].values.astype(np.float32)
        surface_v10 = dataset_surface["v10"].values.astype(np.float32)
        surface_t2m = dataset_surface["t2m"].values.astype(np.float32)

        # Concatenate along variable dimension: (4, 721, 1440)
        surface = np.concatenate(
            (
                surface_mslp[np.newaxis, ...],
                surface_u10[np.newaxis, ...],
                surface_v10[np.newaxis, ...],
                surface_t2m[np.newaxis, ...],
            ),
            axis=0,
        )
        assert surface.shape == (4, 721, 1440)

        return upper, surface

    def __getitem__(self, index: int) -> Tuple:
        """
        Retrieve a single sample from the dataset.

        Returns input and target pairs for weather forecasting and wind power prediction.
        The target is `horizon` hours ahead of the input time.

        Parameters
        ----------
        index : int
            Index of the sample to retrieve (0-based).

        Returns
        -------
        Tuple containing 9 elements:
            input_upper : np.ndarray
                ERA5 upper-level weather data at input time, shape (5, 13, 721, 1440).
            input_surface : np.ndarray
                ERA5 surface weather data at input time, shape (4, 721, 1440).
            input_power : np.ndarray
                Wind park capacity factors mapped to ERA5 grid at input time,
                shape (1, 721, 1440). Values are mean capacity factors per grid cell.
            target_power : np.ndarray
                Wind park capacity factors mapped to ERA5 grid at target time,
                shape (1, 721, 1440).
            target_upper : np.ndarray
                ERA5 upper-level weather data at target time, shape (5, 13, 721, 1440).
            target_surface : np.ndarray
                ERA5 surface weather data at target time, shape (4, 721, 1440).
            periods : Tuple[str, str]
                (start_time, end_time) formatted as strings "YYYYMMDDHH".
            input_mask : np.ndarray
                Binary availability mask for input power data, shape (1, 721, 1440).
                1 indicates valid wind park data exists at that grid cell.
            target_mask : np.ndarray
                Binary availability mask for target power data, shape (1, 721, 1440).
        """
        start_time = self.keys[index]
        end_time = start_time + timedelta(hours=self.horizon)

        # Get ERA5 data
        input_surface_ds = self.era5_surface.sel(time=start_time)
        input_upper_ds = self.era5_upper.sel(time=start_time)
        target_surface_ds = self.era5_surface.sel(time=end_time)
        target_upper_ds = self.era5_upper.sel(time=end_time)

        input_upper, input_surface = self._xr_era5_to_numpy(
            input_upper_ds, input_surface_ds
        )
        target_upper, target_surface = self._xr_era5_to_numpy(
            target_upper_ds, target_surface_ds
        )

        # Get wind park generation data
        # here we get 2 arrays of shape (25,), indicating the indices and corresponding capacity factors of the wind parks at the given time
        # zeros only appear if the capacity / or generation is not well defined
        input_wp_gen, input_wp_mask = self._get_windpark_generation(start_time)
        target_wp_gen, target_wp_mask = self._get_windpark_generation(end_time)

        # Map to ERA5 grid
        # use the index <-> windpark maps to map the capacity factors to the whole 721x1440 grid
        input_power = self._windpark_to_grid(
            input_wp_gen, input_wp_mask, onlyMasks=False
        )
        target_power = self._windpark_to_grid(
            target_wp_gen, target_wp_mask, onlyMasks=False
        )
        input_mask = self._windpark_to_grid(
            input_wp_mask, input_wp_mask, onlyMasks=True
        )
        target_mask = self._windpark_to_grid(
            target_wp_mask, target_wp_mask, onlyMasks=True
        )

        # Time strings
        periods = (start_time.strftime("%Y%m%d%H"), end_time.strftime("%Y%m%d%H"))

        return (
            input_upper,
            input_surface,
            input_power,
            target_power,
            target_upper,
            target_surface,
            periods,
            input_mask,
            target_mask,
        )

    def __len__(self) -> int:
        """
        Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of valid time points that satisfy all temporal constraints
            (present in both datasets and with valid target times).
        """
        return self.length

    def get_windpark_info(self) -> Dict:
        """
        Retrieve metadata about wind parks and dataset time coverage.

        Returns a dictionary containing wind park identifiers, locations, capacities,
        and the temporal range of the dataset.

        Returns
        -------
        Dict
            Dictionary with the following keys:
            - n_windparks : int
                Number of wind parks in the dataset (after exclusions).
            - windpark_ids : np.ndarray
                Array of resource identifiers (resource_mRID) for each wind park.
            - capacities_MW : np.ndarray
                Nominal capacity in MW for each wind park.
            - latitudes : np.ndarray
                Latitude coordinates for each wind park (degrees).
            - longitudes : np.ndarray
                Longitude coordinates for each wind park (degrees, in [0, 360] range).
            - time_range : Tuple[pd.Timestamp, pd.Timestamp]
                (start_time, end_time) of the dataset's valid time range.
        """
        return {
            "n_windparks": len(self.wp_ids),
            "windpark_ids": self.wp_ids,
            "capacities_MW": self.wp_capacities,
            "latitudes": self.wp_lats,
            "longitudes": self.wp_lons,
            "time_range": (self.keys[0], self.keys[-1]),
        }
