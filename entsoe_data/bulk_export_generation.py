#!/usr/bin/env python3
"""
Bulk export of ENTSO-E generation per plant for multiple bidding zones and PSR types.

Features
- Fetch plant/unit topology (A95) to build resource_mRID <- unit_mRID mapping
- Query generation in time chunks with retries and polite pacing
- Aggregate unit-level series to plant (resource_mRID)
- Optional filtering to only plants with coordinates from an Excel/CSV
- Append-safe Zarr output per zone/psr with coordinates and metadata

Usage example
  python bulk_export_generation.py \
    --zones 10YGB----------A 10YDE-807SE---T \
    --psr B18 B19 \
    --start 2020-01-01 --end 2025-01-01 \
    --excel /path/to/coords.xlsx --excel-unit-col unit_mRID --excel-lat-col latitude --excel-lon-col longitude \
    --out-dir /data/entsoe_zarr --chunk-days 7 --sleep-sec 1.0

Requirements
  pip install entsoe-py pandas numpy xarray zarr numcodecs openpyxl tqdm python-dateutil
"""

########################################
# currently nan values are inside the stored zarr, that need to be handled later
########################################

from __future__ import annotations

import argparse
import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm
from entsoe.exceptions import NoMatchingDataError
from dotenv import load_dotenv
import xml.etree.ElementTree as ET
import requests
from urllib.parse import urlencode

# -----------------------------
# Token loading
# -----------------------------


def get_entsoe_token() -> Optional[str]:
    load_dotenv()
    API_KEY = os.getenv("ENTSOE_TOKEN")
    return API_KEY


# -----------------------------
# A95 parsing: Configuration_MarketDocument
# -----------------------------


def parse_config_marketdoc(xml_text: str) -> pd.DataFrame:
    """Parse an ENTSO-E Configuration_MarketDocument (A95) into a flat DataFrame."""
    root = ET.fromstring(xml_text)
    ns = {"ns": "urn:iec62325.351:tc57wg16:451-6:configurationdocument:3:0"}

    rows: List[dict] = []
    for ts in root.findall("ns:TimeSeries", ns):
        plant_mrid = ts.findtext("ns:mRID", namespaces=ns)
        business = ts.findtext("ns:businessType", namespaces=ns)
        impl_date = ts.findtext("ns:implementation_DateAndOrTime.date", namespaces=ns)
        zone = ts.findtext("ns:biddingZone_Domain.mRID", namespaces=ns)
        res_mrid = ts.findtext("ns:registeredResource.mRID", namespaces=ns)
        res_name = ts.findtext("ns:registeredResource.name", namespaces=ns)
        res_loc = ts.findtext("ns:registeredResource.location.name", namespaces=ns)

        psr = ts.find("ns:MktPSRType", ns)
        if psr is None:
            continue
        psr_type = psr.findtext("ns:psrType", namespaces=ns)
        hv_limit = psr.findtext(
            "ns:production_PowerSystemResources.highVoltageLimit", namespaces=ns
        )
        plant_nominal = psr.findtext(
            "ns:nominalIP_PowerSystemResources.nominalP", namespaces=ns
        )

        for unit in psr.findall("ns:GeneratingUnit_PowerSystemResources", ns):
            unit_mrid = unit.findtext("ns:mRID", namespaces=ns)
            unit_name = unit.findtext("ns:name", namespaces=ns)
            unit_nominal = unit.findtext("ns:nominalP", namespaces=ns)

            rows.append(
                {
                    "plant_mRID": plant_mrid,
                    "businessType": business,
                    "implementation_date": impl_date,
                    "bidding_zone": zone,
                    "resource_mRID": res_mrid,
                    "resource_name": res_name,
                    "resource_location": res_loc,
                    "psrType": psr_type,
                    "plant_highVoltage_kV": float(hv_limit) if hv_limit else np.nan,
                    "plant_nominal_MW": (
                        float(plant_nominal) if plant_nominal else np.nan
                    ),
                    "unit_mRID": unit_mrid,
                    "unit_name": unit_name,
                    "unit_nominal_MW": float(unit_nominal) if unit_nominal else np.nan,
                }
            )

    return pd.DataFrame(rows)


# -----------------------------
# A73 parsing: GL_MarketDocument (Generation/Load)
# -----------------------------


def parse_generation_marketdoc(xml_text: str, zone: str) -> pd.DataFrame:
    """Parse an ENTSO-E GL_MarketDocument (A73) into a DataFrame with MultiIndex columns.

    Returns a DataFrame with:
    - Index: datetime (UTC)
    - Columns: MultiIndex with levels (area, name, resolution, eic)
      where eic is the registeredResource.mRID (unit identifier)
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        print(f"    XML parsing error: {e}")
        print(f"    XML preview (first 500 chars): {xml_text[:500]}")
        return pd.DataFrame()

    ns = {"ns": "urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0"}

    # Dictionary to collect time series data: {(area, name, resolution, eic): {timestamp: value}}
    series_dict: Dict[Tuple[str, str, str, str], Dict[pd.Timestamp, float]] = {}

    time_series_elements = root.findall("ns:TimeSeries", ns)
    print(f"    Found {len(time_series_elements)} TimeSeries elements in XML")

    for ts in time_series_elements:
        # Get resource identifier (EIC code)
        resource_mrid = ts.findtext("ns:registeredResource.mRID", namespaces=ns)
        if not resource_mrid:
            continue

        # Get area/zone (can be inBiddingZone or outBiddingZone)
        in_zone = ts.findtext("ns:inBiddingZone_Domain.mRID", namespaces=ns)
        out_zone = ts.findtext("ns:outBiddingZone_Domain.mRID", namespaces=ns)
        area = in_zone if in_zone else (out_zone if out_zone else zone)

        # Get resource name from PowerSystemResources
        psr_type_elem = ts.find("ns:MktPSRType", ns)
        if psr_type_elem is not None:
            psr_resources = psr_type_elem.find("ns:PowerSystemResources", ns)
            if psr_resources is not None:
                resource_name = psr_resources.findtext("ns:name", namespaces=ns) or ""
            else:
                resource_name = ""
        else:
            resource_name = ""

        # Get period information
        period = ts.find("ns:Period", ns)
        if period is None:
            continue

        time_interval = period.find("ns:timeInterval", ns)
        if time_interval is None:
            continue

        start_str = time_interval.findtext("ns:start", namespaces=ns)
        end_str = time_interval.findtext("ns:end", namespaces=ns)
        if not start_str:
            continue

        resolution_str = period.findtext("ns:resolution", namespaces=ns)
        if not resolution_str:
            continue

        # Parse resolution (e.g., "PT60M" -> 60 minutes)
        resolution_minutes = _parse_resolution(resolution_str)
        if resolution_minutes is None:
            continue

        # Parse start time
        start_time = pd.to_datetime(start_str).tz_convert("UTC")

        # Process points
        points = period.findall("ns:Point", ns)
        if not points:
            continue

        # Create column key
        col_key = (area, resource_name, resolution_str, resource_mrid)
        if col_key not in series_dict:
            series_dict[col_key] = {}

        for point in points:
            position_str = point.findtext("ns:position", namespaces=ns)
            quantity_str = point.findtext("ns:quantity", namespaces=ns)

            if not position_str or not quantity_str:
                continue

            try:
                position = int(position_str)
                quantity = float(quantity_str)

                # Calculate timestamp: start + (position - 1) * resolution
                # Position 1 is the first interval, so we subtract 1
                offset_minutes = (position - 1) * resolution_minutes
                timestamp = start_time + pd.Timedelta(minutes=offset_minutes)

                series_dict[col_key][timestamp] = quantity
            except (ValueError, TypeError):
                continue

    if not series_dict:
        print(
            f"    Warning: No time series data extracted. Found {len(time_series_elements)} TimeSeries elements."
        )
        return pd.DataFrame()

    print(f"    Extracted {len(series_dict)} unique time series")

    # Build DataFrame from collected data
    # Get all unique timestamps
    all_timestamps = set()
    for ts_dict in series_dict.values():
        all_timestamps.update(ts_dict.keys())
    all_timestamps = sorted(all_timestamps)

    # Build MultiIndex columns
    columns = list(series_dict.keys())
    multi_index = pd.MultiIndex.from_tuples(
        columns, names=["area", "name", "resolution", "eic"]
    )

    # Build DataFrame
    data = {}
    for col_key in columns:
        ts_dict = series_dict[col_key]
        data[col_key] = [ts_dict.get(ts, np.nan) for ts in all_timestamps]

    df = pd.DataFrame(data, index=all_timestamps, columns=multi_index)
    df.index.name = "time"

    return df


def _parse_resolution(resolution_str: str) -> Optional[int]:
    """Parse ISO 8601 duration string to minutes.

    Examples:
        "PT60M" -> 60
        "PT15M" -> 15
        "PT1H" -> 60
    """
    if not resolution_str.startswith("PT"):
        return None

    resolution_str = resolution_str[2:]  # Remove "PT"
    minutes = 0

    # Parse hours
    if "H" in resolution_str:
        hours_str = resolution_str.split("H")[0]
        try:
            minutes += int(hours_str) * 60
            resolution_str = resolution_str.split("H", 1)[1]
        except (ValueError, IndexError):
            pass

    # Parse minutes
    if "M" in resolution_str:
        mins_str = resolution_str.split("M")[0]
        try:
            minutes += int(mins_str)
        except ValueError:
            pass

    return minutes if minutes > 0 else None


# -----------------------------
# Generation aggregation helpers
# -----------------------------


def build_unit_to_resource_map(df_units: pd.DataFrame) -> Dict[str, str]:
    df = df_units[["unit_mRID", "resource_mRID"]].dropna().drop_duplicates().astype(str)
    return dict(zip(df["unit_mRID"], df["resource_mRID"]))


def aggregate_to_plant(
    gen_df: pd.DataFrame, unit_to_resource: Dict[str, str]
) -> pd.DataFrame:
    """Aggregate generation with columns (area, name, resolution, eic) to columns resource_mRID.
    Drops unknown EICs that cannot be mapped to a plant.
    """
    if not isinstance(gen_df.columns, pd.MultiIndex) or gen_df.columns.nlevels < 4:
        raise ValueError(
            "Expected gen_df.columns to be a 4-level MultiIndex (area, name, resolution, eic)"
        )

    eic_codes = [str(t[-1]) for t in gen_df.columns]
    target_resource = [unit_to_resource.get(eic) for eic in eic_codes]

    keep_mask = [res is not None for res in target_resource]
    if not any(keep_mask):
        return pd.DataFrame(index=gen_df.index)  # nothing mappable

    gen_df = gen_df.loc[:, keep_mask]
    target_resource = [res for res in target_resource if res is not None]

    new_cols = []
    for tup, res in zip(gen_df.columns, target_resource):
        area, name, reso, _ = tup
        new_cols.append((area, name, reso, res))
    new_index = pd.MultiIndex.from_tuples(
        new_cols, names=["area", "name", "resolution", "resource_mRID"]
    )

    reindexed = gen_df.copy()
    reindexed.columns = new_index

    # Group strictly by resource id to aggregate units
    grouped = reindexed.T.groupby(level="resource_mRID").sum(min_count=1).T
    grouped = grouped.sort_index(axis=1)
    return grouped


def safe_sleep(seconds: float) -> None:
    try:
        time.sleep(max(0.0, seconds))
    except KeyboardInterrupt:
        raise


def daterange_chunks(
    start: pd.Timestamp, end: pd.Timestamp, chunk_days: int
) -> Iterable[Tuple[pd.Timestamp, pd.Timestamp]]:
    cur = start
    delta = pd.Timedelta(days=chunk_days)
    while cur < end:
        nxt = min(cur + delta, end)
        yield cur, nxt
        cur = nxt


def normalize_unit_mrid(series: pd.Series) -> pd.Series:
    """Normalize unit_mRID by removing quotes, stripping whitespace, and handling edge cases.

    Handles cases like:
    - '48W00000WLNYO-4-' (with quotes)
    - 22W201902151---T (without quotes)
    - Trailing/leading whitespace
    """
    # Convert to string, handling NaN
    result = series.astype(str)
    # Replace 'nan' string with actual NaN
    result = result.replace("nan", np.nan)
    # Remove quotes (both single and double) and strip
    result = (
        result.str.replace("'", "", regex=False)  # Remove single quotes
        .str.replace('"', "", regex=False)  # Remove double quotes
        .str.strip()  # Strip whitespace
    )
    return result


def read_coords_frame(
    path: Optional[Path], unit_col: str, lat_col: str, lon_col: str
) -> Optional[pd.DataFrame]:
    if path is None:
        return None
    ext = path.suffix.lower()
    if ext in (".xlsx", ".xls"):
        # Read Excel, ensuring unit_mRID column is read as string to preserve quotes if present
        df = pd.read_excel(path, dtype={unit_col: str})
    else:
        df = pd.read_csv(path, dtype={unit_col: str})
    required = [unit_col, lat_col, lon_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in coordinates file {path}: {missing}")

    # Show sample of raw data before normalization
    print(f"  Reading coordinates from {path}")
    print(f"  Sample raw unit_mRID values (first 3): {list(df[unit_col].head(3))}")

    df = df.rename(
        columns={unit_col: "unit_mRID", lat_col: "latitude", lon_col: "longitude"}
    )
    # Normalize unit_mRID to match format from A95 document
    df["unit_mRID"] = normalize_unit_mrid(df["unit_mRID"])

    # Show sample after normalization
    print(
        f"  Sample normalized unit_mRID values (first 3): {list(df['unit_mRID'].head(3))}"
    )

    # Ensure latitude and longitude are numeric
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    # Report how many rows have valid coordinates
    valid_coords = df["latitude"].notna() & df["longitude"].notna()
    print(f"  Found {valid_coords.sum()}/{len(df)} rows with valid coordinates")

    return df


def build_plant_catalog(
    df_units: pd.DataFrame, coords_df: Optional[pd.DataFrame]
) -> pd.DataFrame:
    # Normalize unit_mRID in df_units to match Excel format
    df_units = df_units.copy()
    df_units["unit_mRID"] = normalize_unit_mrid(df_units["unit_mRID"])

    # Per-plant aggregation
    plant_units_map = (
        df_units.groupby(["resource_mRID", "resource_name"], dropna=False)
        .agg(
            unit_mRIDs=(
                "unit_mRID",
                lambda s: sorted(pd.Series(s).dropna().astype(str).unique().tolist()),
            ),
            num_units=("unit_mRID", lambda s: pd.Series(s).dropna().nunique()),
            plant_nominal_MW=("plant_nominal_MW", "first"),
            sum_unit_nominal_MW=("unit_nominal_MW", "sum"),
            psrType=("psrType", "first"),
            bidding_zone=("bidding_zone", "first"),
            implementation_date=("implementation_date", "first"),
        )
        .reset_index()
    )

    if coords_df is not None:
        # Ensure coords_df unit_mRID is also normalized (should already be, but double-check)
        coords_df = coords_df.copy()
        coords_df["unit_mRID"] = normalize_unit_mrid(coords_df["unit_mRID"])

        # Remove rows with NaN unit_mRID from coords_df before merge
        coords_df_clean = coords_df.dropna(subset=["unit_mRID"]).copy()

        # Debug: print some sample unit_mRIDs to verify matching
        sample_units = df_units["unit_mRID"].dropna().unique()[:10]
        sample_coords = coords_df_clean["unit_mRID"].dropna().unique()[:10]
        print(
            f"  Sample unit_mRIDs from A95 ({len(df_units['unit_mRID'].dropna().unique())} unique): {list(sample_units)}"
        )
        print(
            f"  Sample unit_mRIDs from Excel ({len(coords_df_clean['unit_mRID'].dropna().unique())} unique): {list(sample_coords)}"
        )

        # Check for exact matches
        units_set = set(df_units["unit_mRID"].dropna().astype(str))
        coords_set = set(coords_df_clean["unit_mRID"].dropna().astype(str))
        matches = units_set & coords_set
        print(f"  Found {len(matches)} exact matches between A95 and Excel unit_mRIDs")

        units_with_coords = df_units[
            ["resource_mRID", "resource_name", "unit_mRID"]
        ].merge(
            coords_df_clean[["unit_mRID", "latitude", "longitude"]],
            on="unit_mRID",
            how="left",
        )

        # Debug: check how many matches we got
        matched_count = units_with_coords["latitude"].notna().sum()
        total_count = len(units_with_coords)
        print(f"  Matched {matched_count}/{total_count} units with coordinates")

        if matched_count == 0 and total_count > 0:
            # Try to find why matching failed - show some examples
            print(f"  Warning: No matches found! Checking first few values:")
            print(f"    A95 sample: {list(df_units['unit_mRID'].dropna().head(3))}")
            print(
                f"    Excel sample: {list(coords_df_clean['unit_mRID'].dropna().head(3))}"
            )
            # Check if there are any similar values (fuzzy matching)
            for unit_val in list(df_units["unit_mRID"].dropna().head(3)):
                similar = [
                    c
                    for c in coords_df_clean["unit_mRID"].dropna()
                    if str(unit_val) in str(c) or str(c) in str(unit_val)
                ]
                if similar:
                    print(f"    Found similar for '{unit_val}': {similar[:3]}")
        plant_coords = (
            units_with_coords.groupby(["resource_mRID", "resource_name"], dropna=False)[
                ["latitude", "longitude"]
            ]
            .mean(numeric_only=True)
            .reset_index()
        )
        plant_units_map = plant_units_map.merge(
            plant_coords, on=["resource_mRID", "resource_name"], how="left"
        )

    return plant_units_map


def append_or_init_zarr(
    zarr_path: Path,
    gen_df: pd.DataFrame,
    plant_catalog: pd.DataFrame,
    attrs: Dict[str, str],
) -> None:
    """Initialize or append to a Zarr store.
    - time dim appended across runs
    - per-plant variables (lat/lon/name/nominal) written on init only
    """
    zarr_path.parent.mkdir(parents=True, exist_ok=True)

    # Build dataset for this chunk (ensure fixed resource_mRID coordinate)
    time_coord = pd.to_datetime(gen_df.index).tz_convert("UTC").tz_localize(None)

    if not zarr_path.exists():
        # Initialize with a fixed list of resource IDs from the full plant catalog
        resource_ids = (
            plant_catalog["resource_mRID"].astype(str).dropna().unique().tolist()
        )
        resource_ids = sorted(resource_ids)

        # Align plant metadata and generation to the fixed resource list
        plants_meta = plant_catalog.set_index("resource_mRID").reindex(resource_ids)
        gen_aligned = gen_df.reindex(columns=resource_ids)
        # Drop duplicate timestamps within the chunk (keep the last occurrence)
        if getattr(gen_aligned.index, "duplicated", None) is not None:
            gen_aligned = gen_aligned.loc[~gen_aligned.index.duplicated(keep="last")]
        time_coord = (
            pd.to_datetime(gen_aligned.index).tz_convert("UTC").tz_localize(None)
        )

        ds_chunk = xr.Dataset(
            {
                "generation_MW": xr.DataArray(
                    gen_aligned.values,
                    coords={"time": time_coord, "resource_mRID": resource_ids},
                    dims=["time", "resource_mRID"],
                )
            }
        )
        # Attach attrs
        ds_chunk.attrs.update(attrs)
        ds_chunk["generation_MW"].attrs.update(
            {"units": "MW", "long_name": "Wind power generation"}
        )

        # First write: include static per-plant metadata variables
        if {"latitude", "longitude"}.issubset(plants_meta.columns):
            ds_chunk["latitude"] = xr.DataArray(
                plants_meta["latitude"].values,
                coords={"resource_mRID": resource_ids},
                dims=["resource_mRID"],
            )
            ds_chunk["longitude"] = xr.DataArray(
                plants_meta["longitude"].values,
                coords={"resource_mRID": resource_ids},
                dims=["resource_mRID"],
            )
        if "resource_name" in plants_meta.columns:
            ds_chunk["plant_name"] = xr.DataArray(
                plants_meta["resource_name"].values,
                coords={"resource_mRID": resource_ids},
                dims=["resource_mRID"],
            )
        if "plant_nominal_MW" in plants_meta.columns:
            ds_chunk["nominal_capacity_MW"] = xr.DataArray(
                plants_meta["plant_nominal_MW"].values,
                coords={"resource_mRID": resource_ids},
                dims=["resource_mRID"],
            )

        ds_chunk.to_zarr(zarr_path, mode="w", consolidated=True)
        return

    # Append time only: align to existing resource_mRID coordinate in the store
    try:
        ds_existing = xr.open_zarr(str(zarr_path), consolidated=True)
        existing_ids = ds_existing.coords["resource_mRID"].values.tolist()
    except Exception:
        # Fallback: derive from plant catalog to avoid failure
        existing_ids = (
            plant_catalog["resource_mRID"].astype(str).dropna().unique().tolist()
        )
        existing_ids = sorted(existing_ids)

    gen_aligned = gen_df.reindex(columns=existing_ids)
    # Drop duplicate timestamps within the chunk
    if getattr(gen_aligned.index, "duplicated", None) is not None:
        gen_aligned = gen_aligned.loc[~gen_aligned.index.duplicated(keep="last")]
    # Remove times already present in the store
    try:
        existing_times = pd.to_datetime(ds_existing.indexes["time"]).tz_localize(None)
    except Exception:
        existing_times = pd.to_datetime(ds_existing["time"].values).tz_localize(None)
    mask_new = (
        ~pd.to_datetime(gen_aligned.index)
        .tz_convert("UTC")
        .tz_localize(None)
        .isin(existing_times)
    )
    gen_aligned = gen_aligned.loc[mask_new]
    if gen_aligned.empty:
        return
    time_coord = pd.to_datetime(gen_aligned.index).tz_convert("UTC").tz_localize(None)

    ds_chunk = xr.Dataset(
        {
            "generation_MW": xr.DataArray(
                gen_aligned.values,
                coords={"time": time_coord, "resource_mRID": existing_ids},
                dims=["time", "resource_mRID"],
            )
        }
    )
    ds_chunk[["generation_MW"]].to_zarr(
        zarr_path, mode="a", append_dim="time", consolidated=True
    )


def polite_request_with_retries(
    func,
    *args,
    max_retries: int = 10,
    sleep_sec: float = 1.0,
    raise_on_no_data: bool = False,
    **kwargs,
):
    for attempt in range(1, max_retries + 1):
        try:
            return func(*args, **kwargs)
        except NoMatchingDataError:
            # Acceptable: no data for the requested chunk. Do not retry unless explicitly requested.
            if raise_on_no_data:
                raise
            return None
        except (
            requests.exceptions.RequestException,
            requests.exceptions.HTTPError,
        ) as exc:
            # HTTP errors or connection errors - retry with backoff
            print(
                f"Connection/HTTP Error (attempt {attempt}/{max_retries}): {type(exc).__name__}: {exc}"
            )
            if attempt >= max_retries:
                print(f"Max retries ({max_retries}) exceeded. Giving up.")
                raise
            # Simple backoff
            backoff_time = sleep_sec * attempt
            print(f"Connection Error, retrying in {backoff_time} seconds")
            safe_sleep(backoff_time)
        except Exception as exc:  # pragma: no cover
            print(
                f"Unexpected Error (attempt {attempt}/{max_retries}): {type(exc).__name__}: {exc}"
            )
            if attempt >= max_retries:
                print(f"Max retries ({max_retries}) exceeded. Giving up.")
                raise
            # Simple backoff
            backoff_time = sleep_sec * attempt
            print(f"Error, retrying in {backoff_time} seconds")
            safe_sleep(backoff_time)


def direct_request(params):
    base_url = "https://web-api.tp.entsoe.eu/api"
    url = f"{base_url}?{urlencode(params)}&securityToken={get_entsoe_token()}"
    payload = {}
    headers = {}

    response = requests.request("GET", url, headers=headers, data=payload)

    # Check for HTTP errors
    if response.status_code != 200:
        error_msg = f"HTTP {response.status_code}: {response.text[:500]}"
        if response.status_code == 400:
            # Bad request might mean no data available
            raise NoMatchingDataError(error_msg)
        raise requests.exceptions.HTTPError(error_msg)

    # Check if response contains error messages
    if response.text and (
        "No matching data found" in response.text or "No matching data" in response.text
    ):
        raise NoMatchingDataError("No matching data found in API response")

    return response


def query_generation_per_plant_direct(
    zone: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    psr_type: str,
) -> pd.DataFrame:
    """Query generation per plant using direct API request.

    Returns DataFrame with MultiIndex columns (area, name, resolution, eic) and datetime index.
    """
    params = {
        "documentType": "A73",
        "processType": "A16",
        "in_Domain": zone,
        "periodStart": start.strftime("%Y%m%d%H%M"),
        "periodEnd": end.strftime("%Y%m%d%H%M"),
        "PsrType": psr_type,
    }

    try:
        response = direct_request(params)
        if response.status_code != 200:
            raise ValueError(
                f"API returned status {response.status_code}: {response.text[:200]}"
            )

        df = parse_generation_marketdoc(response.text, zone)
        if df.empty:
            print(f"    Warning: Parser returned empty DataFrame for {start} to {end}")
        return df
    except Exception as e:
        print(
            f"    Error in query_generation_per_plant_direct: {type(e).__name__}: {e}"
        )
        raise


def export_zone_psr(
    zone: str,
    psr: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    chunk_days: int,
    sleep_sec: float,
    coords_df: Optional[pd.DataFrame],
    out_dir: Path,
) -> None:
    # 1) Fetch topology (A95)
    params = {
        "documentType": "A95",
        "biddingZone_Domain": zone,
        "BusinessType": "B11",
        "PsrType": psr,
        "implementation_DateAndOrTime": "2025-01-01",
        # end.strftime("%Y-%m-%d"),
    }
    xml_response = polite_request_with_retries(
        direct_request,
        # client._lucca_base_request,
        params=params,
        raise_on_no_data=False,
    )  # type: ignore[attr-defined]
    df_units = parse_config_marketdoc(xml_response.text)

    unit_to_resource = build_unit_to_resource_map(df_units)

    # Plant catalog (+ optional coords)
    plant_catalog = build_plant_catalog(df_units, coords_df)

    # Filter to only plants that have coordinates if provided
    if coords_df is not None and {"latitude", "longitude"}.issubset(
        plant_catalog.columns
    ):
        plant_catalog_filtered = plant_catalog.dropna(
            subset=["latitude", "longitude"]
        ).copy()
    else:
        plant_catalog_filtered = plant_catalog.copy()

    # Output paths
    base_dir = out_dir / zone / psr / "test"
    base_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = base_dir / "plant_catalog.csv"
    zarr_path = base_dir / "generation.zarr"

    # Save plant catalog
    plant_catalog_filtered.to_csv(catalog_path, index=False)

    # 2) Iterate time chunks and export
    attrs = {
        "timezone": "UTC",
        "country_or_zone": zone,
        "psr_type": psr,
        "description": "Generation per plant (aggregated to resource_mRID)",
    }

    for chunk_start, chunk_end in tqdm(
        list(daterange_chunks(start, end, chunk_days)), desc=f"{zone}/{psr}"
    ):
        # Query generation using direct API request
        gen_raw = polite_request_with_retries(
            query_generation_per_plant_direct,
            zone=zone,
            start=chunk_start.tz_convert("UTC"),
            end=chunk_end.tz_convert("UTC"),
            psr_type=psr,
            raise_on_no_data=False,
        )
        if gen_raw is None or gen_raw.empty:
            print(f"  No data returned for {chunk_start} to {chunk_end}")
            continue

        print(f"  Retrieved {len(gen_raw.columns)} columns, {len(gen_raw)} time points")

        # The A73 document returns registeredResource.mRID which is resource_mRID (plant level)
        # So we need to convert the MultiIndex columns from (area, name, resolution, eic)
        # where eic is actually resource_mRID, to simple resource_mRID columns

        # Extract resource_mRIDs from the eic level of MultiIndex
        resource_mrids = [str(t[-1]) for t in gen_raw.columns]

        # Convert MultiIndex to simple columns with resource_mRID
        gen_agg = gen_raw.copy()
        gen_agg.columns = resource_mrids

        # Group by resource_mRID in case there are duplicates (aggregate if multiple units per plant)
        # Use groupby on columns to sum duplicates
        gen_agg = gen_agg.groupby(gen_agg.columns, axis=1).sum(min_count=1)
        gen_agg = gen_agg.sort_index(axis=1)

        if gen_agg.empty:
            print(f"  Aggregated DataFrame is empty")
            continue

        print(
            f"  After processing: {len(gen_agg.columns)} plants, {len(gen_agg)} time points"
        )

        # Filter to plants that exist in the catalog
        catalog_resource_mrids = set(
            plant_catalog_filtered["resource_mRID"].astype(str)
        )
        keep_plants = set(gen_agg.columns.astype(str)) & catalog_resource_mrids

        if not keep_plants:
            print(f"  No matching plants after filtering.")
            print(f"  Available in catalog: {list(catalog_resource_mrids)[:10]}...")
            print(f"  Available in data: {list(gen_agg.columns.astype(str))[:10]}...")
            continue

        gen_agg = gen_agg.loc[:, sorted(keep_plants)]
        print(f"  Final: {len(gen_agg.columns)} plants to write")

        # Append or init Zarr
        append_or_init_zarr(zarr_path, gen_agg, plant_catalog_filtered, attrs)

        # Be polite between API calls
        safe_sleep(sleep_sec)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bulk export ENTSO-E generation per plant to Zarr"
    )
    p.add_argument(
        "--zones",
        nargs="+",
        default="10YBE----------2",
        help="One or more bidding zone EIC codes, e.g. 10YGB----------A",
    )
    p.add_argument(
        "--psr",
        nargs="+",
        default=["B18"],
        help="PSR types, B18 (offshore wind) or B19 (onshore wind) or both",
    )
    p.add_argument("--start", default="2020-01-01", help="Start date YYYY-MM-DD (UTC)")
    p.add_argument("--end", default="2021-02-03", help="End date YYYY-MM-DD (UTC)")
    p.add_argument(
        "--chunk-days", type=int, default=100, help="Chunk size in days for API queries"
    )
    p.add_argument(
        "--sleep-sec",
        type=float,
        default=2.0,
        help="Sleep seconds between API calls (politeness)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/entsoe_data/outputs",
        help="Output base directory for Zarr stores",
    )
    p.add_argument(
        "--excel-on",
        type=Path,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/entsoe_data/locations/model_output_onshore_turbineinfo.xlsx",
        help="Optional Excel/CSV with coordinates keyed by unit id",
    )
    p.add_argument(
        "--excel-off",
        type=Path,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/entsoe_data/locations/modeloutput_offshore_turbineinfo.xlsx",
        help="Optional Excel/CSV with coordinates keyed by unit id",
    )
    p.add_argument(
        "--excel-unit-col",
        default="GenUnitEIC",
        help="Column name in coordinates file for unit ID",
    )
    p.add_argument(
        "--excel-lat-col",
        default="lat",
        help="Latitude column name in coordinates file",
    )
    p.add_argument(
        "--excel-lon-col",
        default="lon",
        help="Longitude column name in coordinates file",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    # Parse times in UTC
    start = pd.Timestamp(args.start, tz="UTC")
    end = pd.Timestamp(args.end, tz="UTC")
    if end <= start:
        raise ValueError("end must be after start")

    token = get_entsoe_token()
    if not token:
        print(
            "No ENTSO-E token found. Set ENTSOE_TOKEN in environment or .env",
            file=sys.stderr,
        )
        sys.exit(1)

    coords_df_off = None
    coords_df_on = None
    if args.excel_off is not None:
        coords_df_off = read_coords_frame(
            args.excel_off, args.excel_unit_col, args.excel_lat_col, args.excel_lon_col
        )
    if args.excel_on is not None:
        coords_df_on = read_coords_frame(
            args.excel_on, args.excel_unit_col, args.excel_lat_col, args.excel_lon_col
        )

    # Handle zones as list (from nargs="+")
    zones_list = args.zones if isinstance(args.zones, list) else [args.zones]

    for zone in zones_list:
        for psr in args.psr:
            if psr == "B18":
                coords_df = coords_df_off
            elif psr == "B19":
                coords_df = coords_df_on
            else:
                raise ValueError(f"Invalid PSR type: {psr}")
            export_zone_psr(
                zone=zone,
                psr=psr,
                start=start,
                end=end,
                chunk_days=args.chunk_days,
                sleep_sec=args.sleep_sec,
                coords_df=coords_df,
                out_dir=args.out_dir,
            )


if __name__ == "__main__":
    main()
