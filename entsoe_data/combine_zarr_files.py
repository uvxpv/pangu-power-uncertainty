#!/usr/bin/env python3
"""
Combine multiple wind park generation Zarr stores with identical schema into one.

- Aligns on the union of time coordinates; missing values remain NaN.
- Concatenates along the resource_mRID dimension and coalesces duplicates
  (prefers first non-NaN across sources when the same wind park appears in
  multiple inputs).

You can run this script directly. By default, it combines the four sources
mentioned by the user and writes a single output Zarr store.
"""

from __future__ import annotations

import argparse
import os
from typing import List, Optional, Dict

import numpy as np
import pandas as pd
import xarray as xr


# Default inputs provided by the user
DEFAULT_INPUTS: List[str] = [
    "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/entsoe_data/doi_10_5061_dryad_w6m905qzk__v20250417/windparks_generation.zarr",
    "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/entsoe_data/outputs/10Y1001A1001A796/B18/generation.zarr",
    "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/entsoe_data/outputs/10YBE----------2/B18/generation.zarr",
]

DEFAULT_OUTPUT: str = (
    "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/entsoe_data/outputs/combined/"
    "windparks_generation_2021_2023_combined.zarr"
)


def _open_zarr_robust(path: str) -> Optional[xr.Dataset]:
    """
    Try opening a Zarr dataset with a couple of sensible fallbacks:
    - Try the path as-is with consolidated metadata
    - Try without consolidated metadata
    - If the path is a directory and not a zarr store, try `<path>/generation.zarr`

    Returns None if opening fails.
    """
    candidates: List[str] = []

    # As provided
    candidates.append(path)

    # If it looks like a parent directory, try a common child store name
    if not path.endswith(".zarr"):
        candidates.append(os.path.join(path, "generation.zarr"))

    # Also try removing a trailing slash duplicate
    if path.endswith("/"):
        stripped = path.rstrip("/")
        candidates.append(stripped)
        candidates.append(os.path.join(stripped, "generation.zarr"))

    tried: Dict[str, Exception] = {}
    for candidate in candidates:
        if not os.path.isdir(candidate):
            continue
        try:
            return xr.open_zarr(candidate, consolidated=True)
        except Exception as e_con:
            tried[candidate] = e_con
            try:
                return xr.open_zarr(candidate, consolidated=False)
            except Exception as e_uncon:
                tried[candidate] = e_uncon
                continue

    return None


def _get_time_index(ds: xr.Dataset) -> pd.DatetimeIndex:
    """Return a pandas DatetimeIndex for the dataset's time coordinate."""
    try:
        return pd.DatetimeIndex(ds.indexes["time"])  # type: ignore[index]
    except Exception:
        return pd.DatetimeIndex(pd.to_datetime(ds["time"].values))


def _union_times(datasets: List[xr.Dataset]) -> pd.DatetimeIndex:
    """Compute the sorted union of the time coordinates across datasets."""
    if not datasets:
        return pd.DatetimeIndex([])
    t_union = _get_time_index(datasets[0])
    for ds in datasets[1:]:
        t_union = t_union.union(_get_time_index(ds))
    return t_union.sort_values()


def _coalesce_duplicate_resource_ids(
    ds_concat: xr.Dataset, rid_dim: str = "resource_mRID"
) -> xr.Dataset:
    """
    Coalesce duplicate entries along rid_dim by taking the first non-NaN
    values across duplicates for each variable using positional indexing.
    """
    if rid_dim not in ds_concat.dims:
        return ds_concat

    rid_values = ds_concat[rid_dim].values
    # Group positions by resource id, treat NaN/None as unique positions
    groups: Dict[object, List[int]] = {}
    for idx, label in enumerate(rid_values):
        try:
            is_missing = pd.isna(label)
        except Exception:
            is_missing = False
        if is_missing or label is None:
            # Use a unique key per position for missing labels
            key = ("__missing__", idx)
        else:
            key = label
        groups.setdefault(key, []).append(idx)

    coalesced_list: List[xr.Dataset] = []
    out_labels: List[object] = []
    for key, positions in groups.items():
        # Merge all positions for the same label using combine_first
        merged = ds_concat.isel({rid_dim: positions[0]})
        for pos in positions[1:]:
            merged = merged.combine_first(ds_concat.isel({rid_dim: pos}))
        # Determine the output label
        label = (
            key[1]
            if isinstance(key, tuple) and key and key[0] == "__missing__"
            else key
        )
        out_labels.append(label)
        merged = merged.expand_dims({rid_dim: [label]})
        coalesced_list.append(merged)

    result = xr.concat(coalesced_list, dim=rid_dim)
    # Ensure rid_dim coordinate has consistent unicode dtype
    result = result.assign_coords({rid_dim: np.asarray(out_labels, dtype="U")})
    try:
        result = result.sortby(rid_dim)
    except Exception:
        pass
    return result


def _sanitize_for_zarr(ds: xr.Dataset, rid_dim: str = "resource_mRID") -> xr.Dataset:
    """Ensure no object-dtype arrays remain that would break Zarr encoding."""
    # Sanitize all coordinates with object dtype by converting to fixed-width unicode
    coord_updates: Dict[str, np.ndarray] = {}
    for cname, cval in ds.coords.items():
        arr = cval.values
        try:
            dtype = arr.dtype  # type: ignore[attr-defined]
        except Exception:
            dtype = None
        if dtype is not None and dtype.kind == "O":
            # Compute in-memory if it is a dask array to avoid object dtypes in zarr
            try:
                from dask.array import Array as DaskArray  # type: ignore

                is_dask = isinstance(cval.data, DaskArray)
            except Exception:
                is_dask = False
            if is_dask:
                arr = np.asarray(cval.compute().values, dtype="U")
            else:
                arr = np.asarray(arr, dtype="U")
            coord_updates[cname] = arr
    if coord_updates:
        ds = ds.assign_coords(coord_updates)

    # Convert any object-typed data variables to numeric or fixed-width unicode
    fixed_vars: Dict[str, xr.DataArray] = {}
    for var_name, da in ds.data_vars.items():
        # If variable name itself is invalid (None/empty), rename it
        if var_name is None or (isinstance(var_name, str) and var_name.strip() == ""):
            safe_name = "var_anon"
        else:
            safe_name = var_name
        try:
            vdtype = da.data.dtype  # type: ignore[attr-defined]
        except Exception:
            vdtype = None
        if vdtype is not None and vdtype.kind == "O":
            # Compute if dask-backed
            try:
                from dask.array import Array as DaskArray  # type: ignore

                if isinstance(da.data, DaskArray):
                    da = da.compute()
            except Exception:
                pass
            # Heuristic: if the variable name suggests categorical/text (e.g., names/ids), keep as string
            name_hint = str(safe_name).lower() if isinstance(safe_name, str) else ""
            if any(
                hint in name_hint
                for hint in [
                    "name",
                    "names",
                    "id",
                    "mrid",
                    "plant",
                    "label",
                    "unit",
                    "country",
                    "region",
                ]
            ):
                da_str = da.astype(str)
                da_str.data = np.asarray(da_str.data, dtype="U")
                fixed_vars[safe_name] = da_str
            else:
                # Try numeric first; if it fails, store as unicode strings
                try:
                    da_num = xr.apply_ufunc(
                        pd.to_numeric, da, kwargs={"errors": "coerce"}
                    )
                    fixed_vars[safe_name] = da_num.astype("float32")
                except Exception:
                    da_str = da.astype(str)
                    da_str.data = np.asarray(da_str.data, dtype="U")
                    fixed_vars[safe_name] = da_str
        else:
            fixed_vars[safe_name] = da

    ds_fixed = xr.Dataset(fixed_vars, coords=ds.coords, attrs=ds.attrs)
    return ds_fixed


def _clear_chunk_encodings(ds: xr.Dataset) -> xr.Dataset:
    """Remove 'chunks' encodings from all variables and coordinates to avoid conflicts."""
    # Data variables
    for var_name in list(ds.data_vars):
        try:
            ds[var_name].encoding.pop("chunks", None)
            ds[var_name].encoding.pop("preferred_chunks", None)
        except Exception:
            pass
    # Coordinates
    for coord_name in list(ds.coords):
        try:
            ds.coords[coord_name].encoding.pop("chunks", None)
            ds.coords[coord_name].encoding.pop("preferred_chunks", None)
        except Exception:
            pass
    return ds


def combine_stores(
    input_paths: List[str], output_path: str, overwrite: bool = False
) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    datasets: List[xr.Dataset] = []
    for p in input_paths:
        ds = _open_zarr_robust(p)
        if ds is None:
            print(f"Warning: could not open Zarr store at '{p}'. Skipping.")
            continue
        datasets.append(ds)

    if not datasets:
        raise RuntimeError(
            "No valid Zarr datasets could be opened from the given inputs."
        )

    # Build union of times and reindex to ensure NaN where missing
    union_times = _union_times(datasets)
    datasets = [ds.reindex(time=union_times) for ds in datasets]

    # Concatenate along resource_mRID
    try:
        concatenated = xr.concat(
            datasets,
            dim="resource_mRID",
            data_vars="all",
            coords="all",
            compat="no_conflicts",
            join="outer",
        )
    except Exception:
        # Fallback without strict compat in case of slight attr mismatches
        concatenated = xr.concat(datasets, dim="resource_mRID", join="outer")

    # Coalesce duplicates (if any) across the resource_mRID dimension
    combined = _coalesce_duplicate_resource_ids(concatenated, rid_dim="resource_mRID")

    # Sanitize for Zarr (avoid dtype=object in coords or variables)
    combined = _sanitize_for_zarr(combined, rid_dim="resource_mRID")
    # Drop conflicting chunk encodings that could cause overlapping dask chunks
    combined = _clear_chunk_encodings(combined)

    # Ensure small 1D coords like latitude/longitude are not dask-backed to prevent chunk overlap errors
    try:
        for coord_name in ["latitude", "longitude", "time", "resource_mRID"]:
            if coord_name in combined.coords:
                combined = combined.assign_coords(
                    {coord_name: np.asarray(combined.coords[coord_name].values)}
                )
    except Exception:
        pass

    # Re-chunk to ensure uniform chunk sizes across variables for Zarr
    try:
        chunks = {}
        if "resource_mRID" in combined.dims:
            chunks["resource_mRID"] = -1  # single chunk along parks
        if "time" in combined.dims:
            # choose a moderate uniform chunk size for time
            chunks["time"] = 1000
        combined = combined.chunk(chunks)
        # Unify chunks across variables
        combined = combined.unify_chunks()
    except Exception:
        pass

    # Attach provenance
    combined = combined.assign_attrs(
        {
            "combined_from": input_paths,
            "note": "Combined by concatenating over resource_mRID and coalescing duplicates; times are unioned.",
        }
    )

    # Write output
    if os.path.exists(output_path):
        if not overwrite:
            raise FileExistsError(
                f"Output path '{output_path}' already exists. Use --overwrite to replace it."
            )
        # Remove existing store for a clean write
        import shutil

        shutil.rmtree(output_path)

    combined.to_zarr(output_path, mode="w")

    # Try to consolidate metadata for faster reads (optional)
    try:
        import zarr  # type: ignore

        zarr.consolidate_metadata(output_path)
    except Exception:
        pass

    print(f"Wrote combined dataset to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine wind park generation Zarr datasets"
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=DEFAULT_INPUTS,
        help="List of input Zarr stores or directories containing 'generation.zarr'",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Output Zarr store path",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output path if it already exists",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    combine_stores(args.inputs, args.output, overwrite=args.overwrite)
