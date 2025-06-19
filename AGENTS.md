
````markdown
# AGENTS.md

## 🧭 Project Purpose
This repository fine-tunes and evaluates Pangu-Weather-based models for power prediction, using ROCm-compatible PyTorch on AMD accelerators.

## 🛠️ Setup Instructions

1. Use **Python 3.9.16**.
2. Clone the repository:
   ```bash
   git clone https://github.com/EliasKng/pangu-power
   cd pangu-power
````

3. Create and activate a virtual environment:

   ```bash
   python3.9 -m venv venv_amd
   source venv_amd/bin/activate
   ```

4. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Uninstall any previously installed PyTorch:

   ```bash
   pip uninstall torch torchvision torchaudio
   ```

6. Install ROCm-compatible PyTorch (required for AMD GPU clusters):

   ```bash
   pip install --force-reinstall -v "torch==2.5.0+rocm6.2" "torchaudio==2.5.0+rocm6.2" "torchvision==0.20.0+rocm6.2" --index-url https://download.pytorch.org/whl/rocm6.2
   ```

## 🚀 Common Commands

### Finetune a model on 4 GPUs

```bash
torchrun --nproc_per_node=4 start_finetune_power.py --dist
```

### Test the best model

```bash
torchrun --nproc_per_node=4 inference.py --dist
```

> ❗ Codex: Do **not** try to access `lsdf` or remote clusters; they are not reachable from GitHub. Assume `config.py` paths are already valid.

## 📁 File Entry Points

* `start_finetune_power.py`: Main script to run training and testing the best model after the training is stopped.
* `pangu_power/finetune/finetune_power.py`: Core orchestration logic.
* `config.py`: All file paths and training parameters.
* `pangu_power/models/`: Model definitions (Conv, PatchRecovery, etc.)
* `uncertainty_approaches`: the newly copied repo, which will be updated to operate on the parameter-efficient finetuned models instead of pangu weather directly

## 📌 Hints for Agents

* Use `torchrun` over `python -m torch.distributed` to avoid MPI issues.
* You don’t need to download data — files are already linked correctly via `config.py`.
* For evaluation, models output RMSE, MAE, and ACC to console and logs.

## 🔍 Test Coverage

Tests are minimal; prefer behavioral observation over `pytest`. If extending test coverage, focus on:

* `train_power.py`
* `load_model()` and distributed setup in `finetune_power.py`
