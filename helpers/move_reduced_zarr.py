#!/usr/bin/env python3
"""
Subset a Zarr store by year and save to:
  /lsdf/kit/imk-tro/projects/Gruppe_Quinting/ls4711/power_forecasts
"""

import argparse
import sys
from pathlib import Path

import xarray as xr
import zarr
from typing import Union


OUT_ROOT = Path("/lsdf/kit/imk-tro/projects/Gruppe_Quinting/ls4711/power_forecasts")


def open_zarr_any(path: str) -> Union[xr.Dataset, xr.DataArray]:
    """Try consolidated first; fall back to non-consolidated."""
    try:
        return xr.open_zarr(path, consolidated=True)
    except Exception:
        return xr.open_zarr(path, consolidated=False)


def main():
    ap = argparse.ArgumentParser(description="Subset Zarr by year and save.")
    ap.add_argument(
        "--input",
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/forecast_output/Lucca_Patch_16_18_1760786826.zarr",
        help="Path to the source .zarr store",
    )
    ap.add_argument(
        "--year", type=int, default=2018, help="Year to extract (e.g., 2018)"
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Allow overwriting an existing output store",
    )
    args = ap.parse_args()

    src = Path(args.input)
    if not Path(src).exists():
        sys.exit(f"ERROR: input not found: {src}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = (
        "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/ls4711/power_forecasts/"
        + "Patch.zarr"
    )

    if Path(out_path).exists() and not args.overwrite:
        sys.exit(
            f"Refusing to overwrite existing store: {out_path}\n"
            f"Use --overwrite to replace it."
        )

    # Load, sort, subset
    ds = open_zarr_any(str(src))
    if "time" not in ds.coords and "time" not in ds.dims:
        sys.exit(
            "ERROR: no 'time' coordinate/dimension found in the source Zarr store."
        )

    ds = ds.sortby("time")
    year = args.year
    sub = ds.sel(time=slice(f"{year}-01-01", f"{year}-12-31"))

    if sub.sizes.get("time", 0) == 0:
        sys.exit(f"ERROR: no timesteps found for year {year}.")

    # Write subset. mode='w' creates/overwrites the store path.
    # We keep encodings as-is; xarray writes variable encodings where present.
    if Path(out_path).exists() and args.overwrite:
        # remove existing store safely
        import shutil

        shutil.rmtree(out_path)

    sub.to_zarr(str(out_path), mode="w")
    # Consolidate metadata for faster future opens
    zarr.consolidate_metadata(str(out_path))

    print(f"Saved subset ({sub.sizes.get('time', 0)} timesteps) to:\n  {out_path}")


if __name__ == "__main__":
    main()
