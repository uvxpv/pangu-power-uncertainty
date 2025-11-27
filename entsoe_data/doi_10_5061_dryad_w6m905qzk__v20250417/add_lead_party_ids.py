#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

DEFAULT_BASE = "https://data.elexon.co.uk/bmrs/api/v1"  # Insights API base

def fetch_bmunits(base: str) -> list[dict]:
    """
    Fetch the full BM Units reference list.
    We hit /reference/bmunits/all and expect a JSON list of dicts
    with keys like elexonBmUnit, leadPartyId, etc.
    """
    url = f"{base.rstrip('/')}/reference/bmunits/all"
    req = Request(url, headers={"Accept": "application/json", "User-Agent": "ids-updater/1.0"})
    try:
        with urlopen(req, timeout=30) as resp:
            data = json.load(resp)
    except HTTPError as e:
        raise SystemExit(f"HTTP {e.code} from {url}: {e.reason}") from e
    except URLError as e:
        raise SystemExit(f"Request failed for {url}: {e}") from e

    # Some APIs wrap data; try to find the list with elexonBmUnit entries
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "elexonBmUnit" in v[0]:
                return v
    raise SystemExit("Could not find BM Units list in response. Inspect payload format.")

def build_lookup(units: list[dict]) -> dict[str, dict]:
    """Map elexonBmUnit -> full record for quick lookup."""
    out = {}
    for rec in units:
        key = rec.get("elexonBmUnit")
        if key:
            out[key] = rec
    return out

def update_ids(ids_path: Path, base: str) -> None:
    # Load ids.json
    try:
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise SystemExit(f"Failed to read {ids_path}: {e}")

    # Fetch BM Units reference list
    units = fetch_bmunits(base)
    lu = build_lookup(units)

    updated, missing = 0, []

    # Walk through your plants
    for plant_name, meta in ids.items():
        code = (meta or {}).get("elexonBmUnit")
        if not code:
            missing.append((plant_name, "NO_CODE"))
            continue
        rec = lu.get(code)
        if not rec:
            missing.append((plant_name, code))
            continue

        lead_party = rec.get("leadPartyId")
        if lead_party is None:
            missing.append((plant_name, f"{code} (no leadPartyId in record)"))
            continue

        # Update in-place
        if ids[plant_name] is None:
            ids[plant_name] = {}
        ids[plant_name]["leadPartyId"] = lead_party
        updated += 1

    # Backup then write
    backup = ids_path.with_suffix(ids_path.suffix + ".bak")
    try:
        if not backup.exists():
            backup.write_text(ids_path.read_text(encoding="utf-8"), encoding="utf-8")
    except Exception as e:
        print(f"Warning: could not write backup {backup}: {e}", file=sys.stderr)

    ids_path.write_text(json.dumps(ids, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    # Report
    print(f"Updated {updated} entries in {ids_path.name}.")
    if missing:
        print("Missing/Not found:")
        for name, info in missing:
            print(f"  - {name}: {info}")

def main():
    ap = argparse.ArgumentParser(description="Add leadPartyId to ids.json using Elexon Insights BM Units reference.")
    ap.add_argument("--ids", default="ids.json", type=Path, help="Path to ids.json")
    ap.add_argument("--base", default=DEFAULT_BASE, help="API base (default: %(default)s)")
    args = ap.parse_args()
    update_ids(args.ids, args.base)

if __name__ == "__main__":
    main()
