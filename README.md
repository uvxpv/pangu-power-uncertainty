# pangu-power-uncertainty

This repository contains the code on adapting the AI weather model **Pangu-Weather** to offshore wind power forecasting, includes a real-data pipeline and extends it with several **uncertainty quantification (UQ)** methods (Gaussian, Perlin, RFP, …).

📄 **Master’s thesis (methods + results):** https://github.com/uvxpv/master-thesis

- `pangu_power/`: **global config** (used in all folders), deterministic models, training/finetuning
- `uncertainty_approaches/`: UQ methods that wrap deterministic models
- `entsoe_data/`: scripts to download and build the real wind park dataset
- `helpers/`: utility scripts (e.g. mean/std computation, ERA5 helpers)

The code was **developed and tested on AMD GPUs with ROCm**.


---

## Origin / Upstream code

This repository builds upon the code base from Elias König’s `pangu-power` repository and was originally forked from:

- <https://github.com/EliasKng/pangu-power>  
- Commit used as starting point: `70a1ae345000c7b550898705c0d6a293ca227a28`

The present repository extends that code with PEFT-based finetuning to real wind power data and additional uncertainty quantification methods.

---

## Installation

### Tested environment

- **OS:** Linux
- **Python:** 3.9
- **PyTorch:** 2.5.0 + ROCm 6.2 (`torch==2.5.0+rocm6.2`)
- **GPU:** AMD ROCm-compatible

Other PyTorch backends (CUDA, CPU-only) might work with suitable wheels from the official PyTorch website, but these setups are **not tested**.

### 1. Clone the repository

```bash
git clone https://github.com/uvxpv/pangu-power-uncertainty.git
cd pangu-power-uncertainty
````

### 2. Create and activate a virtual environment

Using `venv`:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
```

(You can use Conda/Mamba instead if you prefer.)

### 3. Install Python dependencies (without PyTorch)

`requirements.txt` contains all non-PyTorch dependencies (xarray, zarr, scikit-learn, timm, transformers, etc.).
**It does not pin `torch`, `torchvision` or `torchaudio`.**

```bash
pip install -r requirements.txt
```

### 4. Install PyTorch with ROCm support

Install the ROCm wheels from the official PyTorch ROCm index:

```bash
pip install --force-reinstall --no-deps -v \
  "torch==2.5.0+rocm6.2" \
  "torchaudio==2.5.0+rocm6.2" \
  "torchvision==0.20.0+rocm6.2" \
  --index-url https://download.pytorch.org/whl/rocm6.2
```

If you previously installed a different PyTorch build in this environment, you can clean it up first with:

```bash
pip uninstall torch torchvision torchaudio
```

and then re-run the ROCm install command above.

### 5. Install the project as a package (recommended)

The repository includes a `pyproject.toml` so that `pangu_power` and `uncertainty_approaches` can be imported as proper Python packages (e.g. `from pangu_power...` inside `uncertainty_approaches`).

From the repo root:

```bash
pip install -e .
```

This performs an editable install and makes imports like

```python
from pangu_power.training import ...
from uncertainty_approaches.gaussian_noise import ...
```

work from anywhere in the environment.

### 6. Sanity check

Run a quick import test:

```bash
python -c "import torch, pangu_power, uncertainty_approaches; print('Torch:', torch.__version__)"
```

You should see the ROCm PyTorch version printed without errors, e.g. `Torch: 2.5.0+rocm6.2`.
Note: `requirements.txt` installs two additional dependencies (`perlin-numpy`, `isodisreg`)
directly from their public GitHub repositories using PEP 508 URL syntax. 

---

## Data

All required data for training, validation, and inference in the thesis experiments is stored on the **LSDF** (KIT) and is referenced via absolute paths in `pangu_power/config.py` (and related config modules).

* On the LSDF/KIT system used for this work, these paths are already set correctly; **no additional data preparation steps are required** to reproduce the experiments, as long as the referenced files remain available.
* This includes:

  * preprocessed synthetic datasets,
  * reanalysis / forecast fields (e.g. ERA5/IFS),
  * processed ENTSO-E wind park generation data.

These data sets are **not contained in this repository** and cannot be fully reconstructed from the repository alone. The construction of the synthetic dataset and other preprocessing steps are described in the accompanying thesis.

For details on where the files are stored and which datasets are used, see:

* `pangu_power/config.py`
* additional config files referenced from there (e.g. paths for IFS, ERA5, and real wind park zarr stores).

External users who do not have access to the LSDF environment will need to:

* adapt the paths in `config.py` to their own data locations, and
* provide equivalent datasets (synthetic and/or real) if they wish to run the full pipeline.

---

## Repository structure (overview)

* `pangu_power/`
  Core Pangu-Weather model code, training/finetuning scripts, datasets, and the main configuration (`config.py`).

* `uncertainty_approaches/`
  Implementations of uncertainty methods (Gaussian noise, Perlin noise, RFP, …) that operate on deterministic models trained via `pangu_power`.

* `entsoe_data/`
  Scripts to query ENTSO-E and BMRS API endpoints and build a combined wind park generation dataset (zarr) used by both `pangu_power` and `uncertainty_approaches`.

* `helpers/`
  Utility scripts, e.g. computing mean/standard deviations of variables for noise scaling, or building extended ERA5 datasets.

* `notebooks/`
  Jupyter notebooks for analysis and visualisation used in the thesis (plots, diagnostics, etc.).

* `forecast_output/`, `ensemble_forecast_output/`
  Default directories where deterministic and ensemble/UQ outputs are written.

* Root scripts:

  * `start_finetune_power.py` – finetune PEFT-based Pangu-Weather to power on synthetic data
  * `start_finetune_windparks.py` – finetune on real wind park data
  * `inference.py` – deterministic inference using a trained model obtained by one of the above

Per-folder `README.md` files provide more details on how to use each component.

---

## Running deterministic training and inference (look into the other `README.md` files before)

### Finetuning on power (example)

```bash
torchrun --nproc_per_node=4 start_finetune_power.py --dist
```

### Finetuning on real wind parks (example)

```bash
torchrun --nproc_per_node=4 start_finetune_windparks.py --dist
```

### Deterministic inference

```bash
torchrun --nproc_per_node=4 inference.py --dist
```

Adjust `--nproc_per_node` to the number of GPUs on your node.
Paths to data (IFS, ERA5, real wind parks, etc.) are configured in `pangu_power/config.py` and may need to be adapted to your system or user.

---

## Uncertainty approaches

Uncertainty methods live in `uncertainty_approaches/` and operate on deterministic checkpoints produced by `pangu_power`.

A typical workflow is:

1. Train a deterministic model using one of the finetuning scripts.
2. Run a UQ script (e.g. Gaussian noise, Perlin noise, RFP) that:

   * loads the trained model,
   * generates perturbed inputs / ensembles,
   * writes ensemble forecasts to `ensemble_forecast_output/`.

See `uncertainty_approaches/README.md` for method-specific instructions and example commands.
