
# ENTSO-E / UK Wind Park Data

This folder contains scripts to build the **real wind park generation dataset** used by the project.  
The final output is a combined Zarr store that can be consumed by:

- `pangu_power/` (for finetuning on real wind parks)
- `uncertainty_approaches/` (for running UQ methods on real data)

The data come from two main sources:

1. **UK wind farms (BMRS/NGESO)** via a pre-aggregated Dryad dataset  
2. **Continental European wind parks** via the ENTSO-E API

On the LSDF/KIT system used for the thesis, the resulting combined Zarr store is already present at the path configured in `pangu_power/config.py`.

---

## 0. Environment for this folder

For the scripts in `entsoe_data/`, a separate virtual environment was used:

- `venv_entsoe` with dependencies listed in `requirements_entsoe.txt` (located in this folder).

To reproduce the processing steps exactly, create and activate a venv and install:

```bash
python3.9 -m venv venv_entsoe
source venv_entsoe/bin/activate
pip install -r requirements_entsoe.txt
````

---

## 1. UK wind farms (Dryad / BMRS)

### 1.1 Download and place the Dryad dataset

Download the aggregated UK wind generation dataset from:

* DOI: `https://doi.org/10.5061/dryad.w6m905qzk`

On the LSDF system, all CSV files from this dataset are extracted into:

```text
entsoe_data/doi_10_5061_dryad_w6m905qzk__v20250417/
```

To reproduce:

1. Download and extract the Dryad archive.
2. Either:

   * place the extracted CSVs into `entsoe_data/doi_10_5061_dryad_w6m905qzk__v20250417/`, **or**
   * adapt the paths in the scripts to match where you store them.

### 1.2 BMRS unit metadata and ID selection

The Dryad CSVs contain BMRS unit IDs (Elexon BM Unit IDs). Additional metadata is obtained via the BMRS API:

* BMRS units endpoint:
  `https://bmrs.elexon.co.uk/api-documentation/endpoint/reference/bmunits/all`

Workflow used in this repository:

1. **Fetch all units**

   The output from the BMRS `bmunits/all` endpoint was stored as:

   ```text
   units.json
   ```

2. **Select relevant wind units**

   From the Dryad CSV files, the BM Unit IDs corresponding to wind parks were identified manually and collected into:

   ```text
   ids.json
   ```

   This file is included in the repository.

   There is also:

   ```text
   ids_no_leadParty.json
   ```

   which contains the same IDs without lead party information (used as an intermediate result).

3. **Group units by lead party**

   Use:

   ```bash
   python group_by_leadparty.py
   ```

   This script groups units that share the same `leadPartyId` (based on `units.json`) so that generation from individual BM units belonging to the same wind farm operator can be combined.

4. **Add lead-party IDs to `ids.json`**

   Use:

   ```bash
   python add_lead_party_ids.py
   ```

   This script enriches `ids.json` with the `leadPartyId` information (starting from `ids_no_leadParty.json` and the grouping from the previous step).

### 1.3 Locations for UK wind parks

The Dryad/BMRS data do not include geographic coordinates. Locations for the UK wind parks were collected manually and stored in:

```text
locations.json
```

Coordinates were obtained from:

* Wikipedia pages for individual wind farms
* Operator websites
* The Global Wind Power Tracker (Global Energy Monitor)

Each entry in `locations.json` links a wind park / BM unit to its latitude and longitude.

### 1.4 Create UK wind park Zarr store

Finally, the UK wind park time series are converted into a Zarr dataset with:

```bash
python create_windpark_data.py
```

This script:

* Reads the Dryad CSVs,
* Uses `ids.json` (with leadPartyIds) and `locations.json`,
* Aggregates generation by wind park (lead party), and
* Writes a `.zarr` store representing UK wind park generation.

The output path is configured inside `create_windpark_data.py` (and/or referenced from `pangu_power/config.py`).

---

## 2. ENTSO-E generation data (API)

Additional wind generation data for European countries can be collected via the ENTSO-E transparency platform API using:

* `bulk_export_generation.py`

This script queries the API and writes the raw time series into a **Zarr** store.

Requirements:

* A valid **ENTSO-E API key**.
* Proper configuration of countries / bidding zones and time ranges inside `bulk_export_generation.py`.

Run:

```bash
python bulk_export_generation.py
```

This produces an ENTSO-E generation Zarr store (path configured inside the script).

As with the UK data, ENTSO-E time series do not include coordinates by default; coordinates need to be obtained from external sources (e.g. the Global Wind Power Tracker) and mapped to units separately before aggregation or spatial analyses.

---

## 3. Combining UK + ENTSO-E data

Once you have:

* the UK wind park Zarr store from `create_windpark_data.py`, and
* the ENTSO-E Zarr store from `bulk_export_generation.py`,

you can build the final combined dataset using:

* `combine_zarr_files.py`

Run:

```bash
python combine_zarr_files.py
```

This script:

1. Reads the individual Zarr stores (UK + ENTSO-E),
2. Aligns and joins them into a consistent time series dataset,
3. Writes a combined Zarr store (e.g. `windparks_generation_YYYY_YYYY_combined.zarr`).

The output path and filenames are configured inside `combine_zarr_files.py` and/or in the global config (`pangu_power/config.py`). The combined Zarr is what is used by:

* `pangu_power` (for real wind park training and validation),
* `uncertainty_approaches` (for running UQ on real data).

On the LSDF/KIT system, this combined Zarr store is already present at the path referenced from `pangu_power/config.py` under `__C.REAL_WINDPARKS.DATA_PATH`, so no additional processing is required there to run experiments.
