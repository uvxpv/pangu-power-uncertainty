# uncertainty_approaches

This module contains all **uncertainty quantification (UQ)** methods and
evaluation tools built on top of deterministic Pangu-Weather power forecasts.

Each method typically:

- loads a deterministic checkpoint trained via `pangu_power`,
- generates an **ensemble** of forecasts (e.g. via input perturbations),
- writes ensemble outputs to Zarr, which are then evaluated.

---

## Structure

- `crps/`  
  Scripts to compute the **Continuous Ranked Probability Score (CRPS)** from
  ensemble forecasts and corresponding targets stored in Zarr format.
  Evaluation is done for all grid points and time steps for a given ensemble.

- `pit/`  
  Scripts to compute **Probability Integral Transform (PIT)** values from
  ensemble forecasts and targets, again over all grid points and times.

- Method-specific folders  
  One subfolder per UQ method, e.g.:
  - `gaussian_noise/`
  - `perlin_noise/`
  - `rfp/`
  - (and any other methods used in the thesis)

  Each folder contains the code to:
  - load a deterministic model checkpoint,
  - generate perturbed inputs / ensembles according to that method,
  - save ensemble forecasts to a Zarr store.

- `hyperparameter_search.py`  
  Script to **estimate optimal hyperparameters** (e.g. noise scales, window sizes)
  for a given method and predefined grid, using CRPS as the objective.
  It relies on helper functions from `utils.py`.

- `utils.py`  
  Shared utilities for the UQ methods and the hyperparameter search, including
  loading ensembles, computing CRPS, and interfacing with the deterministic model.

---

## Dependencies on other folders

Several UQ methods require **precomputed mean and standard deviation fields**
(for scaling noise, etc.). These are produced by scripts in `helpers/` and are
stored as Zarr files (paths configured in the relevant UQ scripts or global config).

Deterministic model checkpoints are produced by `pangu_power` (finetuning scripts)
and must be available for the UQ methods to run.
