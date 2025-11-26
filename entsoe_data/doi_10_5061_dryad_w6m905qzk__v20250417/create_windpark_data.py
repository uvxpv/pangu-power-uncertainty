"""
Create a Zarr dataset for GB wind parks using CSV, ids.json, and locations.json.

The output mirrors the structure/dtypes of the reference Zarr you used:
- Variables/dims: time (int64 minutes since anchor), resource_mRID
- Data variables: generation_MW(time, resource_mRID), latitude(resource_mRID),
  longitude(resource_mRID), nominal_capacity_MW(resource_mRID), plant_name(resource_mRID)
- Attributes set to match long_name/units and CF-like time attrs
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    import xarray as xr

import numpy as np
import pandas as pd


def _read_ids(ids_path: Path) -> List[Tuple[str, str]]:
    """Read ids.json preserving order and return list of (plant_name, resource_mRID).

    resource_mRID is sourced from the "leadPartyId" for each plant.
    """
    with ids_path.open("r", encoding="utf-8") as fp:
        ids_obj: Dict[str, Dict[str, str]] = json.load(fp)

    result: List[Tuple[str, str]] = []
    for plant_name, meta in ids_obj.items():
        if "leadPartyId" not in meta or not meta["leadPartyId"]:
            raise ValueError(
                f"Missing leadPartyId for plant '{plant_name}' in {ids_path}"
            )
        result.append((plant_name, meta["leadPartyId"]))
    return result


def _read_locations(locations_path: Path) -> Dict[str, Dict[str, float]]:
    """Read locations.json mapping plant_name -> {lat, lon, capacity}."""
    with locations_path.open("r", encoding="utf-8") as fp:
        locs: Dict[str, Dict[str, float]] = json.load(fp)
    # Basic validation for keys
    for plant_name, meta in locs.items():
        for key in ("lat", "lon", "capacity"):
            if key not in meta:
                raise ValueError(
                    f"Missing '{key}' for plant '{plant_name}' in {locations_path}"
                )
    return locs


def _read_generation_series(csv_path: Path) -> pd.Series:
    """Read a CSV with two unnamed columns: time (UTC), energy in MWh.

    Returns a pandas Series indexed by UTC timestamps, values are MW (MWh * 2).
    """
    df = pd.read_csv(
        csv_path, header=None, names=["time", "energy_MWh"], dtype={1: "float64"}
    )

    # Parse datetimes robustly, ensure UTC-aware
    time_parsed = pd.to_datetime(df["time"], utc=True, errors="coerce")
    if time_parsed.isna().any():
        bad = df["time"][time_parsed.isna()].head(3).tolist()
        raise ValueError(
            f"Failed to parse some timestamps in {csv_path}. Examples: {bad}"
        )

    # Convert energy (MWh) to power (MW) by multiplying by 2 (assuming 30-min periods)
    power_mw = df["energy_MWh"].astype("float64") * 2.0

    series = pd.Series(power_mw.values, index=time_parsed)
    series = series.sort_index()
    # Drop duplicate timestamps, keep the last occurrence
    series = series[~series.index.duplicated(keep="last")]
    return series


def _build_dataset(
    data_dir: Path,
    ids_path: Path,
    locations_path: Path,
    anchor: pd.Timestamp,
    time_chunk: int,
) -> Tuple["xr.Dataset", Dict[str, dict]]:
    import xarray as xr
    import numcodecs

    logger = logging.getLogger(__name__)

    # Parse metadata inputs
    plants_and_mrids = _read_ids(ids_path)
    locations = _read_locations(locations_path)
    logger.info("Loaded %d plants from ids and locations", len(plants_and_mrids))

    # Validate all CSVs exist and all locations are available
    missing_csv: List[str] = []
    missing_loc: List[str] = []
    for plant_name, _ in plants_and_mrids:
        csv_path = data_dir / f"{plant_name}.csv"
        if not csv_path.is_file():
            missing_csv.append(str(csv_path))
        if plant_name not in locations:
            missing_loc.append(plant_name)
    if missing_csv:
        raise FileNotFoundError("Missing CSV files: " + ", ".join(missing_csv))
    if missing_loc:
        raise ValueError("Missing locations for plants: " + ", ".join(missing_loc))

    # Read all generation series and collect metadata arrays
    series_list: List[pd.Series] = []
    plant_names: List[str] = []
    resource_mrids: List[str] = []
    latitudes: List[float] = []
    longitudes: List[float] = []
    capacities: List[float] = []

    for idx, (plant_name, resource_mrid) in enumerate(plants_and_mrids, start=1):
        csv_path = data_dir / f"{plant_name}.csv"
        logger.info(
            "[%d/%d] Reading CSV for %s", idx, len(plants_and_mrids), plant_name
        )
        series = _read_generation_series(csv_path)
        series_list.append(series)

        meta = locations[plant_name]
        plant_names.append(plant_name)
        resource_mrids.append(resource_mrid)
        latitudes.append(float(meta["lat"]))
        longitudes.append(float(meta["lon"]))
        capacities.append(float(meta["capacity"]))

    if len(series_list) == 0:
        raise ValueError("No generation series were read.")

    # Union of all timestamps
    union_index = series_list[0].index
    for s in series_list[1:]:
        union_index = union_index.union(s.index)
    union_index = union_index.sort_values()
    logger.info("Unioned timeline length: %d", union_index.shape[0])

    # Convert timestamps to minutes since anchor
    print("anchor", anchor)
    if anchor.tzinfo is None:
        # Assume anchor is UTC if naive
        anchor = anchor.tz_localize("UTC")
        print("case 1")
    else:
        anchor = anchor.tz_convert("UTC")
        print("case 2")

    # Compute minutes since anchor as int64
    minutes_since_anchor = ((union_index - anchor) // pd.Timedelta(minutes=1)).astype(
        "int64"
    )
    print("minutes_since_anchor", minutes_since_anchor)
    # Build 2D array [time, resource]
    num_times = union_index.shape[0]
    num_resources = len(series_list)
    gen_values = np.full((num_times, num_resources), np.nan, dtype="float64")

    for j, s in enumerate(series_list):
        aligned = s.reindex(union_index).to_numpy(dtype="float64")
        gen_values[:, j] = aligned

    # Create arrays for coordinates and variables with required dtypes
    resource_mrid_arr = np.array(resource_mrids, dtype="U16")
    plant_name_arr = np.array(plant_names, dtype=object)
    lat_arr = np.array(latitudes, dtype="float64")
    lon_arr = np.array(longitudes, dtype="float64")
    cap_arr = np.array(capacities, dtype="float64")

    time_arr = minutes_since_anchor.to_numpy(dtype="int64")
    print("time_arr", time_arr)
    ds = xr.Dataset(
        data_vars=dict(
            generation_MW=(
                ("time", "resource_mRID"),
                gen_values,
                {"long_name": "Wind power generation", "units": "MW"},
            ),
            latitude=("resource_mRID", lat_arr),
            longitude=("resource_mRID", lon_arr),
            nominal_capacity_MW=("resource_mRID", cap_arr),
            plant_name=("resource_mRID", plant_name_arr),
        ),
        coords=dict(
            time=(
                "time",
                time_arr,
                {
                    "units": "minutes since 2020-09-01 00:00:00",
                    "calendar": "proleptic_gregorian",
                },
            ),
            resource_mRID=("resource_mRID", resource_mrid_arr),
        ),
    )
    logger.info(
        "Built dataset with dims time=%d, resource_mRID=%d", num_times, num_resources
    )

    # Zarr encoding to match structure: chunks and compressors
    blosc = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=1)

    encoding = {
        "generation_MW": {
            "chunks": (int(time_chunk), int(num_resources)),
            "compressor": blosc,
            "dtype": "float64",
        },
        "time": {
            "chunks": (int(time_chunk),),
            "compressor": blosc,
            "dtype": "int64",
        },
        "latitude": {"chunks": (int(num_resources),), "compressor": blosc},
        "longitude": {"chunks": (int(num_resources),), "compressor": blosc},
        "nominal_capacity_MW": {"chunks": (int(num_resources),), "compressor": blosc},
        "plant_name": {
            "chunks": (int(num_resources),),
            "compressor": blosc,
        },
        "resource_mRID": {
            "chunks": (int(num_resources),),
            "compressor": blosc,
            # Keep fixed-length unicode (no vlen filter)
            "dtype": "U16",
        },
    }

    # Adjust time coordinate attrs to reflect the provided anchor
    ds["time"].attrs["calendar"] = "proleptic_gregorian"
    anchor_utc = (
        anchor.tz_convert("UTC")
        if anchor.tzinfo is not None
        else anchor.tz_localize("UTC")
    )
    ds["time"].attrs["units"] = "minutes since " + anchor_utc.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    return ds, encoding


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a consolidated Zarr dataset for GB wind parks with the same "
            "structure and dtypes as the reference .zmetadata."
        )
    )
    default_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable progress logging to console",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_dir,
        help="Directory containing the CSV files and JSON metadata",
    )
    parser.add_argument(
        "--ids",
        type=Path,
        default=default_dir / "ids.json",
        help="Path to ids.json (maps plant to leadPartyId)",
    )
    parser.add_argument(
        "--locations",
        type=Path,
        default=default_dir / "locations.json",
        help="Path to locations.json (lat/lon/capacity per plant)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=default_dir / "windparks_generation.zarr",
        help="Path to output Zarr store (file)",
    )
    parser.add_argument(
        "--anchor",
        type=str,
        default="2020-09-01T00:00:00Z",
        help="Anchor timestamp for time units (minutes since <anchor>) in UTC",
    )
    parser.add_argument(
        "--time-chunk",
        type=int,
        default=912,
        help="Chunk length along time dimension",
    )

    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    anchor_ts = pd.Timestamp(args.anchor)

    # Build dataset and write Zarr
    ds, encoding = _build_dataset(
        data_dir=args.data_dir,
        ids_path=args.ids,
        locations_path=args.locations,
        anchor=anchor_ts,
        time_chunk=args.time_chunk,
    )

    # Only import heavy libs after parsing, to make --help quick
    import xarray as xr  # noqa: F401  (ensures type references resolve at runtime)

    # Overwrite any existing store
    # consolidated=True will write .zmetadata for faster opening
    logging.info("Writing Zarr to %s", args.out)
    ds.to_zarr(store=args.out, mode="w", consolidated=True, encoding=encoding)
    logging.info("Done writing Zarr")


if __name__ == "__main__":
    main()
