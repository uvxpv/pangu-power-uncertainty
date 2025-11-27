import zarr

# Path to your Zarr directory
zarr_path = '/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/Ensemble_Forecast_RFP_100000.zarr'

# Consolidate metadata (creates or updates .zmetadata)
zarr.consolidate_metadata(zarr_path)

print(f"Metadata consolidation complete for: {zarr_path}")
