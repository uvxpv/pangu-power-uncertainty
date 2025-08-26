"""
Dataset class for loading wind park generation data from zarr files.
This dataset handles 18 wind parks with partial availability between 2015-2020.
"""

from typing import List, Tuple, Optional, Dict
import xarray as xr
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from datetime import datetime, timedelta
import warnings


class WindParkDataset(Dataset):
    """Dataset for wind park generation data with ERA5 weather data."""
    
    def __init__(
        self,
        filepath_era5: str,
        filepath_windpark: str,
        startDate: str = "20150101",
        endDate: str = "20200920",
        freq: str = "6h",
        horizon: int = 24,
        seed: int = 1234,
    ) -> None:
        """
        Initialize WindParkDataset.
        
        Parameters
        ----------
        filepath_era5 : str
            Path to ERA5 weather data zarr file
        filepath_windpark : str
            Path to wind park generation zarr file
        startDate : str
            Start date in format YYYYMMDD
        endDate : str
            End date in format YYYYMMDD
        freq : str
            Frequency of samples (e.g., '6h', '12h')
        horizon : int
            Forecast horizon in hours
        seed : int
            Random seed for reproducibility
        """
        self.horizon = horizon
        np.random.seed(seed)
        
        # Load ERA5 data
        self.era5_upper, self.era5_surface = self._load_era5_data(filepath_era5)
        
        # Load wind park data
        # TODO: remove this once we have all windparks in the dataset for a long enough timespan
        # windparks_with_values_in_2015 = ['48WSTN00000RREWF', '48WSTN0000BOWLWY', '48WSTN0000BURBWH', '48WSTN0000GNFSWJ', '48WSTN0000GRGBW9', '48WSTN0000GYMRWD', '48WSTN0000LARYWP', '48WSTN0000LNCSW1', '48WSTN0000WDNSOV', '48WSTN0000WLNYWV']

        # windparks_to_exclude = ["TKWFL", "STATKRA1", "DONG001", "GYMOWL"]
        valid_windparks = ['ABERDEEN', 'DONG009', 'BOWL001', 'DONG010', 'DUDGEON', 'EAOWIND', 'GALOWFL', 'GGOWL', 'DONG005', 'DONG013', 'HMBRWNDL', 'HYWINDSC', 'LINCSWFL', 'LAOWF', 'ORMONDE', 'DONG011', 'RAMPION', 'ROBINRIG', 'DONG003', 'DONG012', 'MWLWODS1', 'DONG008']
        self.windpark_data = xr.open_zarr(filepath_windpark).sel(resource_mRID=valid_windparks)
        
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
            set(all_times).intersection(era5_times).intersection(self.windpark_times).intersection(target_windpark_times)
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
        """Load ERA5 upper and surface data."""
        era5_data = xr.open_zarr(filepath)

        # the mapping/renaming is only needed when loading from intial era5 path in the config file
        # in the new one the names are already inplace 
        # variable_mapping = {
        #     "geopotential": "z",
        #     "specific_humidity": "q",
        #     "temperature": "t",
        #     "u_component_of_wind": "u",
        #     "v_component_of_wind": "v",
        #     "mean_sea_level_pressure": "msl",
        #     "10m_u_component_of_wind": "u10",
        #     "10m_v_component_of_wind": "v10",
        #     "2m_temperature": "t2m",
        # }
        
        # Split into upper and surface variables
        upper_vars = ["z", "q", "t", "u", "v"]
        surface_vars = ["msl", "u10", "v10", "t2m"]

        # Select and rename variables according to the mapping
        # era5_data = era5_data[list(variable_mapping.keys())].rename(variable_mapping)
        
        era5_upper = era5_data[upper_vars]
        era5_surface = era5_data[surface_vars]
        
        return era5_upper, era5_surface
    
    def _setup_windpark_coordinates(self) -> None:
        """Setup coordinate mapping for wind parks to ERA5 grid."""
        # Get wind park locations
        self.wp_lats = self.windpark_data.latitude.values
        # longitude ranges from -180 to 180 and needs to be converted to 0-360
        wp_lons_raw = self.windpark_data.longitude.values
        self.wp_lons = xr.where(
            wp_lons_raw < 0, 
            wp_lons_raw + 360, 
            wp_lons_raw
        )
        self.wp_ids = self.windpark_data.resource_mRID.values
        self.wp_capacities = self.windpark_data.nominal_capacity_MW.values
        
        # Get ERA5 grid
        era5_lats = self.era5_surface.latitude.values
        era5_lons = self.era5_surface.longitude.values
        
        # Create mapping from wind parks to nearest ERA5 grid points
        # map from windpark index to grid index, e.g. {0: (131, 1432),...}
        self.wp_to_grid = {}
        for i, (lat, lon) in enumerate(zip(self.wp_lats, self.wp_lons)):
            if not np.isnan(lat) and not np.isnan(lon):
                # Find nearest ERA5 grid point
                lat_idx = np.argmin(np.abs(era5_lats - lat))
                lon_idx = np.argmin(np.abs(era5_lons - lon))
                self.wp_to_grid[i] = (lat_idx, lon_idx)
            else:
                self.wp_to_grid[i] = None

        # Group wind parks that fall onto the same ERA5 grid point
        # e.g.  {(144, 1426): [14, 18, 20],...} maps the different wind parks to the same grid point, so just wp_to_grid with interchanged keys and values
        self.grid_to_wps = {}
        for wp_idx, grid_idx in self.wp_to_grid.items():
            if grid_idx is not None:
                if grid_idx not in self.grid_to_wps:
                    self.grid_to_wps[grid_idx] = []
                self.grid_to_wps[grid_idx].append(wp_idx) # filling the array with the windpark indices for each grid point
                
    def _get_windpark_generation(self, time: pd.Timestamp) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get wind park generation and availability mask for given time.
        
        Returns
        -------
        generation : np.ndarray
            Generation values normalized by capacity (0-1 range)
        mask : np.ndarray
            Binary mask indicating data availability (1=available, 0=missing)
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
    
    def _windpark_to_grid(self, wp_data: np.ndarray, wp_mask: np.ndarray, onlyMasks: bool = False) -> np.ndarray:
        """
        Map wind park data to ERA5 grid.
        can be used in two types of ways with different inputs:
        - wp_data: capacity factors, wp_mask: availability mask
        - when using an capacity factor array and a mask, the mask is used to filter the capacity factors and the result is a grid with the capacity factors of the available wind parks
        - when inputing the mask for wp_data as well, the result is a grid with the availability mask of the wind parks
        Parameters
        ----------
        wp_data : np.ndarray
            Wind park capacity factors (shape: n_windparks,), e.g. [0.5, 0.3, 0.2, ...]
        wp_mask : np.ndarray
            Availability mask (shape: n_windparks,), e.g. [1, 1, 1, ...]
        aggregate : str
            Aggregation to use when multiple wind parks share a grid point.
            Supported values:
                - "mean": average capacity factor across available wind parks
                - "any": grid cell is 1 if any wind park has data (for masks)
            
        Returns
        -------
        grid_data : np.ndarray
            Data on ERA5 grid (shape: 1, lat, lon)
        """
        # Get ERA5 grid dimensions
        n_lat = len(self.era5_surface.latitude) # 721
        n_lon = len(self.era5_surface.longitude) # 1440
        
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
        Input
            xr.Dataset upper, surface
        Return
            numpy array upper, surface
        """

        upper_z = dataset_upper["z"].values.astype(np.float32)  # (13,721,1440)
        upper_q = dataset_upper["q"].values.astype(np.float32)
        upper_t = dataset_upper["t"].values.astype(np.float32)
        upper_u = dataset_upper["u"].values.astype(np.float32)
        upper_v = dataset_upper["v"].values.astype(np.float32)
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
        # levels in descending order, require new memory space
        upper = upper[:, ::-1, :, :].copy()

        surface_mslp = dataset_surface["msl"].values.astype(np.float32)  # (721,1440)
        surface_u10 = dataset_surface["u10"].values.astype(np.float32)
        surface_v10 = dataset_surface["v10"].values.astype(np.float32)
        surface_t2m = dataset_surface["t2m"].values.astype(np.float32)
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
        Get dataset item.
        
        Returns
        -------
        Tuple containing:
            - input_upper: ERA5 upper level data
            - input_surface: ERA5 surface data  
            - input_power: Wind park generation at t
            - target_power: Wind park generation at t+horizon
            - target_upper: ERA5 upper at t+horizon
            - target_surface: ERA5 surface at t+horizon
            - periods: (start_time, end_time) as strings
            - input_mask: Availability mask at t
            - target_mask: Availability mask at t+horizon
        """
        start_time = self.keys[index]
        end_time = start_time + timedelta(hours=self.horizon)
        
        # Get ERA5 data
        input_surface_ds = self.era5_surface.sel(time=start_time)
        input_upper_ds = self.era5_upper.sel(time=start_time)
        target_surface_ds = self.era5_surface.sel(time=end_time)
        target_upper_ds = self.era5_upper.sel(time=end_time)
        
        input_upper, input_surface = self._xr_era5_to_numpy(input_upper_ds, input_surface_ds)
        target_upper, target_surface = self._xr_era5_to_numpy(target_upper_ds, target_surface_ds)
        
        # Get wind park generation data
        # here we get 2 arrays of shape (22,), indicating the indices and corresponding capacity factors of the wind parks at the given time
        # zeros only appear if the capacity / or generation is not well defined
        input_wp_gen, input_wp_mask = self._get_windpark_generation(start_time)
        target_wp_gen, target_wp_mask = self._get_windpark_generation(end_time)
        
        # Map to ERA5 grid
        # use the index <-> windpark maps to map the capacity factors to the whole 721x1440 grid
        input_power = self._windpark_to_grid(input_wp_gen, input_wp_mask, onlyMasks=False)
        target_power = self._windpark_to_grid(target_wp_gen, target_wp_mask, onlyMasks=False)
        input_mask = self._windpark_to_grid(input_wp_mask, input_wp_mask, onlyMasks=True)
        target_mask = self._windpark_to_grid(target_wp_mask, target_wp_mask, onlyMasks=True)
        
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
        """Return dataset length."""
        return self.length
    
    def get_windpark_info(self) -> Dict:
        """Get information about wind parks in dataset."""
        return {
            'n_windparks': len(self.wp_ids),
            'windpark_ids': self.wp_ids,
            'capacities_MW': self.wp_capacities,
            'latitudes': self.wp_lats,
            'longitudes': self.wp_lons,
            'time_range': (self.keys[0], self.keys[-1]),
        }
