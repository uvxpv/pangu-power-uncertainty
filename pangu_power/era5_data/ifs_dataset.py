from torch.utils.data import Dataset
import xarray as xr
import numpy as np
import torch
import glob, os
import pandas as pd

class IFS_Dataset(Dataset):
    def __init__(self,
                 ifs_path: str,
                 upper_vars: list[str],
                 surface_vars: list[str],
                 filepath_power: str,
                 horizon: int,
                 device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                 ensemble_size: int = 50) -> None:
        # load all files
        self.pl_files  = sorted(glob.glob(os.path.join(ifs_path,  "fc_pf_*_pl.nc")))
        self.sfc_files = sorted(glob.glob(os.path.join(ifs_path, "fc_pf_*_sfc.nc")))
        assert len(self.pl_files) == len(self.sfc_files), "PL/SFC not equal length!"
        self.upper_vars   = upper_vars
        self.sfc_dataset = xr.open_dataset(self.sfc_files[0])
        self.pl_dataset = xr.open_dataset(self.pl_files[0])
        self.lat = self.sfc_dataset["lat"].values
        self.lon = self.sfc_dataset["lon"].values
        self.surface_vars = surface_vars
        self.device = device
        self.horizon = horizon
        self.power = self._load_power_data(filepath_power)
        self.E = ensemble_size



    def __len__(self):
        # total samples = days * members
        return len(self.pl_files)
    
    def __getitem__(self, idx):
        # ! is based on assumption that the pressure levels are in descending order, otherwise need to reverse the order, like in EnergyDataset
        # The files only exists for 2022 for which we have power data as well.
        """
        For a given index idx, the function returns the data stored in the idx-th day file 
        in the format given above in the __init__ function.
        Which includes 50 ensemble members from the IFS (ECWMF). 
        Returns:
            upper_np: [E,n_vars,plev,lat,lon]
            surface_np: [E,n_surf,lat,lon]
            input_power: [1,lat,lon]
            target_power: [1,lat,lon]
            upper_np_copy: [E,n_vars,plev,lat,lon]
            surface_np_copy: [E,n_surf,lat,lon]
            (start_time_str, end_time_str): (str, str)
        """
        # day_idx    = idx // self.E
        # open files (only metadata – lazy)
        upper_dataset  = xr.open_dataset(self.pl_files[idx])
        surface_dataset = xr.open_dataset(self.sfc_files[idx])

        # read time coordinates
        # ds_pl.time contains 50 equal entries – we take the first one
        start_time = upper_dataset.time.values[0]  
        start_time = pd.to_datetime(start_time)    # e.g. Timestamp("2022-01-01T00:00:00")
        end_time = start_time + pd.Timedelta(hours=self.horizon)
        start_time_str = start_time.strftime("%Y%m%d%H")
        end_time_str = end_time.strftime("%Y%m%d%H")

        # Instead: for each var in upper_vars, get shape (member, plev,lat,lon)
        upper_arrs = [ upper_dataset[var].values  for var in self.upper_vars ]
        upper_np = np.stack(upper_arrs, axis=1) # → (member, n_vars,plev,lat,lon), n_vars=5, plev=13

        # analog surface: ds_sfc.time is ensemble‐axis
        surface_arrs = [ surface_dataset[var].values for var in self.surface_vars ]
        surface_np   = np.stack(surface_arrs, axis=1)  # → (n_surf,lat,lon)

        # Get power datasets (target) and force the target dataset to have the same longitudes and latitudes as the input dataset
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

        upper_np_copy  = upper_np.copy()
        surface_np_copy  = surface_np.copy()
        return (
            upper_np,    # [n_vars,plev,lat,lon]
            surface_np,    # [n_surf,lat,lon]
            input_power,   # [1,lat,lon]
            target_power,  # [1,lat,lon]
            upper_np_copy,   # [n_vars,plev,lat,lon]
            surface_np_copy,   # [n_surf,lat,lon]
            (start_time_str, end_time_str) 
        )
    # commented out for now, but uses the _xr_power_to_numpy function
    # def __getitem__(self, idx):
    #     # treat idx as the day‐index only:
    #     day_idx = idx

    #     # 1) open PL + SFC files for that day (lazy)
    #     upper_ds   = xr.open_dataset(self.pl_files[day_idx])
    #     surface_ds = xr.open_dataset(self.sfc_files[day_idx])

    #     # 2) read start/end times
    #     t0 = pd.to_datetime(upper_ds.time.values[0])
    #     t1 = t0 + pd.Timedelta(hours=self.horizon)
    #     t0_str = t0.strftime("%Y%m%d%H")
    #     t1_str = t1.strftime("%Y%m%d%H")

    #     # 3) pull in ALL ensemble members at once:
    #     #    for each var we get shape (ensemble=E, plev, lat, lon)
    #     #    stacking over axis=1 gives (E, n_up_vars, plev, lat, lon)
    #     up_list = [upper_ds[var].values for var in self.upper_vars]
    #     upper_np = np.stack(up_list, axis=1)  # → (E, n_up_vars, plev, lat, lon)

    #     sf_list  = [surface_ds[var].values for var in self.surface_vars]
    #     surface_np = np.stack(sf_list, axis=1)  # → (E, n_surf_vars, lat, lon)

    #     # 4) power in/out (no ensemble dim)
    #     pw0 = self.power.sel(time=t0).reindex(
    #             longitude=surface_ds["lon"],
    #             latitude =surface_ds["lat"],
    #             method=None
    #         ).fillna(0).values.astype(np.float32)[None]  # (1, lat, lon)
    #     pw1 = self.power.sel(time=t1).reindex(
    #             longitude=surface_ds["lon"],
    #             latitude =surface_ds["lat"],
    #             method=None
    #         ).fillna(0).values.astype(np.float32)[None]

    #     # 5) convert to torch (or return numpy if you prefer)
    #     upper_t   = torch.from_numpy(upper_np).float().to(self.device)
    #     surface_t = torch.from_numpy(surface_np).float().to(self.device)
    #     input_pw  = torch.from_numpy(pw0).float().to(self.device)
    #     target_pw = torch.from_numpy(pw1).float().to(self.device)

    #     # make copies for the LoRA‐scripts’ expected return
    #     upper_copy   = upper_t.clone()
    #     surface_copy = surface_t.clone()

    #     return (
    #         upper_t,      # (E, n_up_vars, plev, lat, lon)
    #         surface_t,    # (E, n_surf_vars, lat, lon)
    #         input_pw,     # (1, lat, lon)
    #         target_pw,    # (1, lat, lon)
    #         upper_copy,   # dummy, same shape as upper_t
    #         surface_copy, # dummy, same shape as surface_t
    #         (t0_str, t1_str)
    #     )

    @staticmethod
    def _xr_power_to_numpy(dataset):
        """
        Input
            xr.Dataset power
        Return
            numpy array power
        """

        power = dataset["wofcfr"].values.astype(np.float32)
        power = power[np.newaxis, ...]
        assert power.shape == (1, 721, 1440)

        return power

    @staticmethod
    def _load_power_data(filepath: str) -> xr.Dataset:
        """
        Load power data from a Zarr dataset file.

        This function reads a dataset from the specified file path using the Zarr engine,
        adjusts the longitude values to be within the range [0, 360), and sorts the dataset
        by longitude, since the range of longitudes is -22 to 45.5 degrees, which makes it impossible to merge
        with era5 data.

        Args:
            filepath (str): The path to the Zarr dataset file.

        Returns:
            xr.Dataset: The loaded and processed power dataset.
        """
        power = xr.open_dataset(filepath, engine="zarr")
        power["longitude"] = power["longitude"] % 360
        power = power.sortby("longitude")
        return power