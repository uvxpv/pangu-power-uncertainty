import argparse
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import xarray as xr

try:
    import zarr
    from numcodecs import Blosc
except Exception:  # pragma: no cover - optional compression
    zarr = None
    Blosc = None


VARIABLE_MAPPING: Dict[str, str] = {
    # source name in NetCDF -> target variable name in Zarr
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

SURFACE_VARIABLES: List[str] = ["msl", "u10", "v10", "t2m"]
PRESSURE_LEVEL_VARIABLES: List[str] = ["z", "q", "t", "u", "v"]


def build_file_path(base_dir: str, year: int, month: int, suffix: str) -> str:
    """Return absolute path to monthly file, e.g. era5_2021-01_pl.nc."""
    filename = f"era5_{year:04d}-{month:02d}_{suffix}.nc"
    return os.path.join(base_dir, filename)


def _get_open_chunks(time: int, level: int, lat: int, lon: int) -> Dict[str, int]:
    """Chunks dictionary for opening NetCDF prior to renaming dims.

    Include common alias dimension names so that chunking applies regardless of variant.
    Unknown dimensions are ignored by xarray when opening.
    """
    return {
        # time variants
        "valid_time": time,
        "time": time,
        # level variants
        "pressure_level": level,
        "plev": level,
        "isobaricInhPa": level,
        "level": level,
        # horizontal variants
        "latitude": lat,
        "lat": lat,
        "longitude": lon,
        "lon": lon,
    }


def _get_final_chunks(
    time: int, level: int, lat: int, lon: int, is_sfc: bool
) -> Dict[str, int]:
    if is_sfc:
        return {"time": time, "latitude": lat, "longitude": lon}
    else:
        return {"time": time, "level": level, "latitude": lat, "longitude": lon}


def _drop_extra_dims_and_coords(ds: xr.Dataset) -> xr.Dataset:
    """Drop or squeeze non-required dims/coords like number and expver."""
    if "number" in ds.dims:
        # Select first ensemble member if present
        ds = ds.isel(number=0, drop=True)
    if "expver" in ds.variables:
        # ERA5 operational/back-extension indicator per time; not needed here
        try:
            ds = ds.drop_vars("expver")
        except Exception:
            # In some cases, expver is a coordinate on time; drop accordingly
            ds = ds.reset_coords(names=["expver"], drop=True)
    return ds


def _rename_dims(ds: xr.Dataset) -> xr.Dataset:
    dim_rename: Dict[str, str] = {}
    # time
    if "valid_time" in ds.dims:
        dim_rename["valid_time"] = "time"
    # level
    if "pressure_level" in ds.dims:
        dim_rename["pressure_level"] = "level"
    if "plev" in ds.dims:
        dim_rename["plev"] = "level"
    if "isobaricInhPa" in ds.dims:
        dim_rename["isobaricInhPa"] = "level"
    # horizontal
    if "lat" in ds.dims:
        dim_rename["lat"] = "latitude"
    if "lon" in ds.dims:
        dim_rename["lon"] = "longitude"
    if dim_rename:
        ds = ds.rename(dim_rename)
    return ds


ALIAS_VARIABLE_MAPPING: Dict[str, str] = {
    # Uppercase/short-code aliases seen in older months
    # Pressure-level
    "Z": "z",
    "Q": "q",
    "T": "t",
    "U": "u",
    "V": "v",
    # Surface
    "U10M": "u10",
    "V10M": "v10",
    "T2M": "t2m",
    "MSL": "msl",
}


TARGET_VARIABLES = set(SURFACE_VARIABLES + PRESSURE_LEVEL_VARIABLES)


def _rename_variables(ds: xr.Dataset) -> xr.Dataset:
    # Build rename map from both long-name mapping and alias mapping
    rename_map: Dict[str, str] = {}

    # 1) long descriptive names present in dataset
    for src_name, target_name in VARIABLE_MAPPING.items():
        if src_name in ds.data_vars:
            # avoid collisions if target already exists
            if target_name in ds.data_vars and src_name != target_name:
                continue
            rename_map[src_name] = target_name

    # 2) uppercase/short-code aliases
    for alias_name, target_name in ALIAS_VARIABLE_MAPPING.items():
        if alias_name in ds.data_vars:
            if target_name in ds.data_vars and alias_name != target_name:
                continue
            rename_map[alias_name] = target_name

    if rename_map:
        ds = ds.rename(rename_map)
    return ds


def _cast_and_sort_coords(ds: xr.Dataset) -> xr.Dataset:
    if "latitude" in ds.coords:
        ds = ds.assign_coords(latitude=ds["latitude"].astype("float32"))
        ds = ds.sortby("latitude", ascending=False)  # 90 -> -90
    if "longitude" in ds.coords:
        ds = ds.assign_coords(longitude=ds["longitude"].astype("float32"))
        ds = ds.sortby("longitude")  # 0 -> 359.75
    if "level" in ds.coords:
        # Standardize to integer hPa levels. Some files provide Pa (5000..100000).
        level = ds["level"]
        units = str(level.attrs.get("units", "")).lower()
        needs_div_100 = False
        try:
            # Try to infer from units or magnitude
            if units in {"pa", "pascal", "pascals"}:
                needs_div_100 = True
            else:
                max_val = float(level.max())
                needs_div_100 = max_val > 1500.0
        except Exception:
            pass

        if needs_div_100:
            level_hpa = (level / 100.0).round().astype("int32")
            ds = ds.assign_coords(level=level_hpa)
            try:
                ds["level"].attrs["units"] = "hPa"
            except Exception:
                pass
        else:
            ds = ds.assign_coords(level=level.astype("int32"))
        # Ensure ascending order (50, 100, ..., 1000)
        ds = ds.sortby("level")
    return ds


def _transpose_vars(ds: xr.Dataset) -> xr.Dataset:
    for var_name in list(ds.data_vars):
        dims = ds[var_name].dims
        if ("level" in dims) and (dims != ("time", "level", "latitude", "longitude")):
            ds[var_name] = ds[var_name].transpose(
                "time", "level", "latitude", "longitude"
            )
        elif ("level" not in dims) and (dims != ("time", "latitude", "longitude")):
            ds[var_name] = ds[var_name].transpose("time", "latitude", "longitude")
    return ds


def _astype_float32_variables(ds: xr.Dataset) -> xr.Dataset:
    for var_name in list(ds.data_vars):
        if np.issubdtype(ds[var_name].dtype, np.floating):
            ds[var_name] = ds[var_name].astype("float32")
    return ds


def open_and_normalize_dataset(
    filepath: str,
    keep_variables: List[str],
    open_chunks: Dict[str, int],
    final_chunks: Dict[str, int],
) -> Optional[xr.Dataset]:
    if not os.path.exists(filepath):
        logging.warning("Missing file: %s", filepath)
        return None

    logging.info("Opening %s", filepath)
    # engine netcdf4 offers broad compatibility; fallback to default if unavailable
    try:
        ds = xr.open_dataset(
            filepath, chunks=open_chunks, decode_times=True, engine="netcdf4"
        )
    except Exception:
        ds = xr.open_dataset(filepath, chunks=open_chunks, decode_times=True)
    ds = _drop_extra_dims_and_coords(ds)
    ds = _rename_dims(ds)
    ds = _rename_variables(ds)

    # Keep only the variables we care about for this dataset
    selected = [v for v in keep_variables if v in ds.data_vars]
    if not selected:
        logging.warning("ds.data_vars.keys(): %s", list(ds.data_vars.keys()))
        logging.warning("keep_variables: %s", keep_variables)
        logging.warning("No requested variables present in %s. Skipping.", filepath)
        return None
    ds = ds[selected]

    ds = _cast_and_sort_coords(ds)
    ds = _transpose_vars(ds)

    # Apply dask chunking for writing
    ds = ds.chunk(final_chunks)
    ds = _astype_float32_variables(ds)
    return ds


def merge_pl_and_sfc(
    ds_pl: Optional[xr.Dataset],
    ds_sfc: Optional[xr.Dataset],
) -> Optional[xr.Dataset]:
    datasets = [ds for ds in [ds_pl, ds_sfc] if ds is not None]
    if not datasets:
        return None
    if len(datasets) == 1:
        return datasets[0]
    # Using join="outer" is safer across months/files; coordinates should be identical anyway
    merged = xr.merge(datasets, compat="no_conflicts", join="outer")
    return merged


def ensure_compressor() -> Optional[Blosc]:
    if Blosc is None:
        return None
    return Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)


def build_encoding(ds: xr.Dataset) -> Dict[str, Dict]:
    compressor = ensure_compressor()
    encoding: Dict[str, Dict] = {}
    for var_name in ds.data_vars:
        encoding[var_name] = {}
        if compressor is not None:
            encoding[var_name]["compressor"] = compressor
    # Coordinates: do not compress time; compress others if desired
    return encoding


def write_month(
    ds: xr.Dataset,
    store_path: str,
    is_first: bool,
) -> None:
    if is_first:
        encoding = build_encoding(ds)
        logging.info("Initializing Zarr store: %s", store_path)
        ds.to_zarr(store_path, mode="w", encoding=encoding, compute=True)
    else:
        logging.info("Appending to Zarr store: %s", store_path)
        # IMPORTANT: Do not pass encoding when appending to avoid
        # "variable X already exists, but encoding was provided" errors.
        ds.to_zarr(store_path, mode="a", append_dim="time", compute=True)


def consolidate_metadata(store_path: str) -> None:
    if zarr is None:
        logging.info("zarr not available; skipping metadata consolidation")
        return
    logging.info("Consolidating Zarr metadata: %s", store_path)
    store = zarr.DirectoryStore(store_path)
    zarr.convenience.consolidate_metadata(store)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create ERA5 2021-2023 Zarr store from monthly NetCDF pl/sfc files."
    )
    parser.add_argument(
        "--base-dir",
        default="/lsdf/kit/imk-tro/projects/Gruppe_Quinting/ec.era5",
        help="Directory containing monthly NetCDF files (era5_YYYY-MM_pl.nc and era5_YYYY-MM_sfc.nc)",
    )
    parser.add_argument(
        "--out",
        default="/home/hk-project-ftp/ls4711/era5_2021_2023_721x1440.zarr",
        help="Target Zarr store path",
    )
    parser.add_argument("--start-year", type=int, default=2021)
    parser.add_argument("--end-year", type=int, default=2023)
    parser.add_argument(
        "--time-chunk",
        type=int,
        default=1,
        help="Chunk size along time (1 means per-timestamp chunks)",
    )
    parser.add_argument(
        "--level-chunk",
        type=int,
        default=13,
        help="Chunk size along level for pl variables",
    )
    parser.add_argument(
        "--lat-chunk", type=int, default=721, help="Chunk size along latitude"
    )
    parser.add_argument(
        "--lon-chunk", type=int, default=1440, help="Chunk size along longitude"
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing Zarr store if it exists",
    )
    parser.add_argument(
        "--no-consolidate",
        action="store_true",
        help="Skip Zarr metadata consolidation at end",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    base_dir: str = args.base_dir
    out_store: str = args.out

    # Check if output store exists
    store_exists = os.path.exists(out_store)
    if store_exists and not args.append:
        raise FileExistsError(
            f"Zarr store already exists at {out_store}. "
            "Use --append flag to append to existing store, or remove the existing store manually."
        )

    open_chunks = _get_open_chunks(
        args.time_chunk, args.level_chunk, args.lat_chunk, args.lon_chunk
    )
    pl_final_chunks = _get_final_chunks(
        args.time_chunk, args.level_chunk, args.lat_chunk, args.lon_chunk, is_sfc=False
    )
    sfc_final_chunks = _get_final_chunks(
        args.time_chunk, args.level_chunk, args.lat_chunk, args.lon_chunk, is_sfc=True
    )

    # If store already exists and --append is set, we should append.
    is_first = not store_exists
    for year in range(args.start_year, args.end_year + 1):
        for month in range(1, 13):
            pl_path = build_file_path(base_dir, year, month, "pl")
            sfc_path = build_file_path(base_dir, year, month, "sfc")

            if not os.path.exists(pl_path) and not os.path.exists(sfc_path):
                logging.warning("No files found for %04d-%02d; skipping", year, month)
                continue

            ds_pl = open_and_normalize_dataset(
                pl_path, PRESSURE_LEVEL_VARIABLES, open_chunks, pl_final_chunks
            )
            ds_sfc = open_and_normalize_dataset(
                sfc_path, SURFACE_VARIABLES, open_chunks, sfc_final_chunks
            )

            ds_month = merge_pl_and_sfc(ds_pl, ds_sfc)
            if ds_month is None:
                logging.warning(
                    "No data for %04d-%02d after filtering; skipping", year, month
                )
                continue

            # Sanity-check dims exist as expected
            if "time" not in ds_month.dims:
                logging.error(
                    "Dataset for %04d-%02d has no 'time' dimension; skipping",
                    year,
                    month,
                )
                continue

            write_month(ds_month, out_store, is_first=is_first)
            is_first = False

    if not args.no_consolidate:
        consolidate_metadata(out_store)

    logging.info("Done. Zarr store written to: %s", out_store)


if __name__ == "__main__":
    main()
