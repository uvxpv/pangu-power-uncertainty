#!/usr/bin/env python3
"""
Group elexonBmUnit values by leadPartyId from units.json.

Usage:
  python group_units.py [input_json] [output_json]

Defaults:
  input_json  = units.json
  output_json = grouped_by_leadPartyId.json
"""

import json
import sys
from collections import defaultdict

def main():
    input_path = sys.argv[1] if len(sys.argv) > 1 else "units.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "grouped_by_leadPartyId.json"

    try:
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        sys.exit(f"Input file not found: {input_path}")
    except json.JSONDecodeError as e:
        sys.exit(f"Invalid JSON in {input_path}: {e}")

    if not isinstance(data, list):
        sys.exit("Expected a JSON array at the top level.")

    # Map: leadPartyId -> list of elexonBmUnit (dedup, preserve order)
    grouped = defaultdict(list)
    seen = defaultdict(set)

    for idx, item in enumerate(data):
        fuelType = item.get("fuelType")
        if fuelType != "WIND":
            continue
        if not isinstance(item, dict):
            # Skip non-object entries safely
            continue
        lead = item.get("leadPartyId")
        unit = item.get("elexonBmUnit")
        if lead is None or unit is None:
            # Skip if either key is missing/null
            continue
        if unit not in seen[lead]:
            grouped[lead].append(unit)
            seen[lead].add(unit)

    # Convert to a plain dict for JSON serialization (optionally sort keys)
    result = dict(sorted(grouped.items(), key=lambda kv: kv[0]))

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
            f.write("\n")
    except OSError as e:
        sys.exit(f"Failed to write {output_path}: {e}")

    print(f"Wrote {output_path} with {len(result)} leadPartyId group(s).")

if __name__ == "__main__":
    print("Starting group_by_leadparty.py")
    main()
