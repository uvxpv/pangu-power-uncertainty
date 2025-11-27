# helpers

This folder contains **standalone utility scripts** that support data preparation and analysis for the project.

> These files are **not intended to be imported as a library** from other modules.  
> They are used as one-off tools (command-line scripts / notebooks) during preprocessing and experimentation.

Typical functionality includes:

- **ERA5 dataset construction**  
  Scripts to build larger ERA5 datasets from existing monthly ERA5 files, so they can be used by `pangu_power` and `uncertainty_approaches`.

- **Pangu-Weather forecasting helpers**  
  Utility code to run Pangu-Weather forecasts that are used in the visualizations in the training scripts in `pangu_power`

- **Mean / standard deviation computation**  
  Scripts to compute per-variable mean and standard deviation over a given time frame, which are then stored (e.g. as Zarr) and used for scaling in the uncertainty methods (noise generation, ensembles).

For concrete details on paths, time ranges, and output formats, please refer to the docstrings and comments inside the individual scripts.
