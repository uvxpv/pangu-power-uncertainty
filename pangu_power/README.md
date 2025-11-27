# pangu_power

This module contains the **core deterministic modelling part** of the project:
Pangu-Weather architectures, datasets, and finetuning logic for wind power
forecasting (synthetic and real data).

---

## Structure

- `models/`  
  All model and architecture definitions, including:
  - Pangu-Weather backbone
  - Power forecasting heads
  - PEFT variants used in the thesis

- `finetune/`  
  Finetuning logic and entry points:
  - one script for **synthetic data** finetuning
  - one script for **real wind park data** finetuning  
  (they share most of the core logic but differ in data sources and setup)

- `era5_data/`  
  Repository-wide configuration and dataset definitions, including:
  - the main `config.py` used across the project
  - dataset classes / loaders for ERA5 and related fields
  - paths to IFS initial conditions (used later by the UQ methods in `uncertainty_approaches`)

The root-level scripts `start_finetune_power.py`, `start_finetune_windparks.py`, and `inference.py`
use this package to run deterministic training and inference.
