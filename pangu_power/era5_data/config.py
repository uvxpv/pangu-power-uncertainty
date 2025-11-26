# This file was only marginally adapted, new config entries were added

from types import SimpleNamespace as ConfigNamespace
import os
import torch

__C = ConfigNamespace()
cfg = __C
__C.ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

__C.GLOBAL = ConfigNamespace()

for dirs in [
    __C.ROOT_DIR,
    "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power",
]:
    if os.path.exists(dirs):
        __C.GLOBAL.PATH = dirs
assert __C.GLOBAL.PATH is not None
__C.GLOBAL.SEED = 99
__C.GLOBAL.NUM_THREADS = 16

# Paths
__C.PG_INPUT_PATH = "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/om1434/"
assert __C.PG_INPUT_PATH is not None

__C.PG_OUT_PATH = os.path.join(__C.GLOBAL.PATH, "result")
assert __C.PG_OUT_PATH is not None

__C.ERA5_PATH = "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/ec.era5/1959-2023_01_10-wb13-6h-1440x721.zarr"
__C.ERA5_PATH_21_22_23 = "/home/hk-project-ftp/ls4711/era5_2021_2023_721x1440.zarr"
__C.POWER_PATH = (
    "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/om1434/offshore/offshore.zarr"
)
__C.PANGU_AUX_DATA_PATH = "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/om1434/aux_data"
# Land sea mask path
__C.LSM_PATH = (
    "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/om1434/offshore/lsm_global.zarr"
)
# Mean Power path
__C.MEAN_POWER_PATH = (
    "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/om1434/mean_power_per_grid_point.npy"
)
__C.POWER_CURVE_PATH = "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/om1434/power_curves/wind_turbine_power_curves.csv"

# Pangu pre-inferenced outputs: outputs that have been pre-inferenced with Pangu and are used for visualization
__C.PANGU_INFERENCE_OUTPUTS = (
    "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/om1434/pangu_outputs"
)

__C.PANGU_INFERENCE_OUTPUTS_WINDPARKS = (
    "/home/hk-project-ftp/ls4711/pangu_outputs/model_output"
)

__C.ERA5_UPPER_LEVELS = [
    "1000",
    "925",
    "850",
    "700",
    "600",
    "500",
    "400",
    "300",
    "250",
    "200",
    "150",
    "100",
    "50",
]
__C.ERA5_SURFACE_VARIABLES = ["msl", "u10", "v10", "t2m"]
__C.ERA5_UPPER_VARIABLES = ["z", "q", "t", "u", "v"]

__C.PG = ConfigNamespace()
__C.PG.HORIZON = 24  # Forecast horizon
# Use land sea mask when calculating loss (set for all: train, val, test)
__C.PG.USE_LSM = True

__C.PG.TRAIN = ConfigNamespace()
__C.PG.TRAIN.EPOCHS = 50
__C.PG.TRAIN.LR = 1e-4  # 5e-6  # 5e-4
__C.PG.TRAIN.WEIGHT_DECAY = 1e-4  # 3e-6
__C.PG.TRAIN.START_TIME = "20160101"
__C.PG.TRAIN.END_TIME = "20161226"
__C.PG.TRAIN.FREQUENCY = "6h"
__C.PG.TRAIN.BATCH_SIZE = 1  # Per used GPU
__C.PG.TRAIN.UPPER_WEIGHTS = [3.00, 0.60, 1.50, 0.77, 0.54]
__C.PG.TRAIN.SURFACE_WEIGHTS = [1.50, 0.77, 0.66, 3.00]
__C.PG.TRAIN.SAVE_INTERVAL = 5
__C.PG.TRAIN.USE_LSM = __C.PG.USE_LSM

__C.PG.VAL = ConfigNamespace()
__C.PG.VAL.START_TIME = "20170101"
__C.PG.VAL.END_TIME = "20171226"  # for some reason data at the end is missing for the pangu outputs, but one could reproduce them
__C.PG.VAL.FREQUENCY = "48h"
__C.PG.VAL.BATCH_SIZE = 1
__C.PG.VAL.INTERVAL = 1
__C.PG.VAL.USE_LSM = __C.PG.USE_LSM

__C.PG.TEST = ConfigNamespace()
__C.PG.TEST.START_TIME = "20160101"
__C.PG.TEST.END_TIME = "20181231"
__C.PG.TEST.FREQUENCY = "24h"
__C.PG.TEST.BATCH_SIZE = 1
__C.PG.TEST.USE_LSM = __C.PG.USE_LSM

# Shorten training for testing purposes
__C.PG.TRAIN.EPOCHS = 50
# __C.PG.TRAIN.END_TIME = "20160102"
# __C.PG.VAL.END_TIME = "20170108"
# __C.PG.TEST.END_TIME = "20180108"


__C.PG.BENCHMARK = ConfigNamespace()

# the real pangu pretrained model with .onnx, which is not used in this repo anymore
__C.PG.BENCHMARK.PRETRAIN_24 = os.path.join(
    __C.PG_INPUT_PATH,
    "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/om1434/pretrained_model/pangu_weather_24.onnx",
)
# the pangu pretrained model (pytorch version) with .pth, which is used in this repo
__C.PG.BENCHMARK.PRETRAIN_24_torch = os.path.join(
    __C.PG_INPUT_PATH,
    "/lsdf/kit/imk-tro/projects/Gruppe_Quinting/om1434/pretrained_model/pangu_weather_24_torch.pth",
)

__C.POWER = ConfigNamespace()

# Specifies if the model should be trained from scratch (pretrained pangu weights will be used) or if a checkpoint should be used.
__C.POWER.USE_CHECKPOINT = False
# If POWER.USE_CHECKPOINT == True: Select the checkpoint to start the training from. The model is loaded from the checkpoint.
# use patchrecovery with upsample checkpoint, but train lora+patchrecovery from here on the real windparks from uk
__C.POWER.CHECKPOINT = "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/Lucca_Upsample_Patch/24/models/best_checkpoint.pth"
# Specify the type of model to be initialized, must match the model type in the checkpoint
# Can be:
# - PanguPowerPatchRecovery: Replaces the patch recovery layer of pangu with a new convolution that aims to predict power
# - PanguPowerPatchRecoveryUpsample: Same as PanguPowerPatchRecovery but upsample layer weights are unfrozen
# - PanguPowerConv: Adds convolutional layers to the output of pangu to use pangus output to predict power
# - PanguPowerConvSigmoid: Same as PanguPowerConv but with a sigmoid activation function at the end
__C.POWER.MODEL_TYPE = "PanguPowerPatchRecovery"


# ***** LORA *****
# Contains hyperparameters for LORA. Works best with MODEL_TYPE="PanguPowerPatchRecovery".
__C.POWER.LORA = True  # Whether to use LORA. If POWER.USE_CHECKPOINT == True, the checkpoint must have been trained with LORA, too. Only if we load a

__C.LORA = ConfigNamespace()
__C.LORA.R = 1
__C.LORA.LORA_ALPHA = 2
__C.LORA.LORA_DROPOUT = 0.1


# ***** PowerConv *****
# Contains hyperparameters for PanguPowerConv
__C.POWERCONV = ConfigNamespace()
__C.POWERCONV.IN_CHANNELS = 28
__C.POWERCONV.OUT_CHANNELS = [64, 128, 64, 1]
__C.POWERCONV.KERNEL_SIZE = 3
__C.POWERCONV.STRIDE = 1
__C.POWERCONV.PADDING = 1
# First convolutional layer may have different kernel size and padding
__C.POWERCONV.KERNEL_SIZE_FIRST = __C.POWERCONV.KERNEL_SIZE
__C.POWERCONV.PADDING_FIRST = __C.POWERCONV.PADDING


# Contains the power curve of Vestas Offshore V164-8000, which is used to calculate power from wind speed in the CDS dataset:
# Power curves can be found at:
# https://confluence.ecmwf.int/display/CKB/Climate+and+energy+indicators+for+Europe+datasets%3A+Technical+description+of+methodologies+followed+in+the+development+of+each+product
__C.POWER_CURVE_OFFSHORE = {
    0: 0.0,
    3.5: 0.0,
    4: 0.00875,
    4.5: 0.01875,
    5: 0.035,
    5.5: 0.063125,
    6: 0.09375,
    6.5: 0.1375,
    7: 0.18125,
    7.5: 0.240625,
    8: 0.3,
    8.5: 0.38625,
    9: 0.4725,
    9.5: 0.58625,
    10: 0.7,
    10.5: 0.79875,
    11: 0.8975,
    11.5: 0.95,
    12: 0.96875,
    12.5: 0.990625,
    13: 1.0,
    25: 1.0,
    25.000000001: 0.0,
    500: 0.0,
}
# Same, but here in kW instead of capacity factors
__C.POWER_CURVE_OFFSHORE_kW = {
    # No power below 3.5 m/s
    0: 0,
    3.5: 0,
    4: 70,
    4.5: 150,
    5: 280,
    5.5: 505,
    6: 750,
    6.5: 1100,
    7: 1450,
    7.5: 1925,
    8: 2400,
    8.5: 3090,
    9: 3780,
    9.5: 4690,
    10: 5600,
    10.5: 6390,
    11: 7180,
    11.5: 7600,
    12: 7750,
    12.5: 7925,
    # Max power at 12.5-25 m/s
    13: 8000,
    25: 8000,
    # Power cut-off at 25 m/s
    25.000000001: 0,
    500: 0.0,
}

# IFS Dataset
__C.IFS_PATH = (
    "/lsdf/kit/imk-tro/projects/MOD/Gruppe_Grams/nk2448/2023_FourCastNet/Pangu"
)
__C.IFS_UPPER_VARIABLES = ["Z", "Q", "T", "U", "V"]
__C.IFS_SURFACE_VARIABLES = ["MSL", "U10M", "V10M", "T2M"]

# Real Windpark Data
__C.REAL_WINDPARKS = ConfigNamespace()
__C.REAL_WINDPARKS.EXCLUDE_WINDPARKS = ["DONG001", "GYMOWL", "STATKRA1", "TKWFL"]
__C.REAL_WINDPARKS.DATA_PATH = "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/entsoe-data/outputs/combined/windparks_generation_2021_2023_combined.zarr"  # "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/entsoe-data/doi_10_5061_dryad_w6m905qzk__v20250417/windparks_generation.zarr"
__C.REAL_WINDPARKS.TRAIN = ConfigNamespace()
__C.REAL_WINDPARKS.TRAIN.START_TIME = "20210101"
__C.REAL_WINDPARKS.TRAIN.END_TIME = "20211231"
__C.REAL_WINDPARKS.TRAIN.FREQUENCY = "6h"  # can currently not be set below 24h, as we don't have the data for that, only when using the old era5 path

__C.REAL_WINDPARKS.VAL = ConfigNamespace()
__C.REAL_WINDPARKS.VAL.START_TIME = "20230101"
__C.REAL_WINDPARKS.VAL.END_TIME = "20231231"
__C.REAL_WINDPARKS.VAL.FREQUENCY = "24h"

__C.REAL_WINDPARKS.TEST = ConfigNamespace()
__C.REAL_WINDPARKS.TEST.START_TIME = "20230101"
__C.REAL_WINDPARKS.TEST.END_TIME = "20231231"
__C.REAL_WINDPARKS.TEST.FREQUENCY = "24h"

# Uncertainty Approaches
__C.UQ = ConfigNamespace()
__C.UQ.SYNTH = ConfigNamespace()
__C.UQ.REAL = ConfigNamespace()
__C.UQ.SYNTH.MEAN_STDS_PATH = "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/helpers/mean_stds_2019_2020_corrected.zarr"
__C.UQ.REAL.MEAN_STDS_PATH = "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/helpers/mean_stds_2022_corrected.zarr"

# deterministic model paths used for initial condition perturbation
# obtained via pangu-power-uncertainty/start_finetune_windparks.py or pangu-power-uncertainty/start_finetune_power.py
__C.UQ.SYNTH.MODEL_PATH = "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/Lucca_Upsample_Patch/24/models/best_model.pth"
__C.UQ.REAL.MODEL_PATH = "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/real_data/lora_ups_r16_from_ups/models/best_model.pth"

# Gaussian Perturbation
__C.UQ.GAUSSIAN = ConfigNamespace()
__C.UQ.GAUSSIAN.OUTPUT_DIR = "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/gaussian_noise"
__C.UQ.GAUSSIAN.NUM_BATCHES = 1
__C.UQ.GAUSSIAN.ENSEMBLE_SIZE = 5
__C.UQ.GAUSSIAN.NOISE_SCALE = 0.1
__C.UQ.GAUSSIAN.START_TIME = "20220101"
__C.UQ.GAUSSIAN.END_TIME = "20221231"
__C.UQ.GAUSSIAN.FREQUENCY = "24h"
__C.UQ.GAUSSIAN.USE_WINDPARK_INDICES = False

# Perlin Noise Perturbation
__C.UQ.PERLIN = ConfigNamespace()
__C.UQ.PERLIN.OUTPUT_DIR = "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/perlin_noise"
__C.UQ.PERLIN.NUM_BATCHES = 1
__C.UQ.PERLIN.ENSEMBLE_SIZE = 5
__C.UQ.PERLIN.NOISE_SCALE = 1
__C.UQ.PERLIN.START_TIME = "20220101"
__C.UQ.PERLIN.END_TIME = "20221231"
__C.UQ.PERLIN.FREQUENCY = "24h"
__C.UQ.PERLIN.USE_WINDPARK_INDICES = True

# RFP: Random Field Perturbation
__C.RFP = ConfigNamespace()
__C.RFP.YEARS = [2018, 2019, 2020]  # years to sample from for RFP
__C.RFP.WINDOW_DAYS = 20  # window size in days around target DOY for RFP sampling

__C.UQ.RFP = ConfigNamespace()
__C.UQ.RFP.OUTPUT_DIR = (
    "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/rfp"
)
__C.UQ.RFP.NUM_BATCHES = 1
__C.UQ.RFP.ENSEMBLE_SIZE = 5
__C.UQ.RFP.NOISE_SCALE = 1e8
__C.UQ.RFP.START_TIME = "20220101"
__C.UQ.RFP.END_TIME = "20221231"
__C.UQ.RFP.FREQUENCY = "24h"
__C.UQ.RFP.USE_WINDPARK_INDICES = True

# IFS Perturbation
__C.UQ.IFS = ConfigNamespace()
__C.UQ.IFS.OUTPUT_DIR = (
    "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/ifs"
)
__C.UQ.IFS.NUM_BATCHES = 1
__C.UQ.IFS.USE_WINDPARK_INDICES = True

# Hyperparameter Search
__C.UQ.HYPERPARAMETER_SEARCH = ConfigNamespace()
__C.UQ.HYPERPARAMETER_SEARCH.OUTPUT_DIR = "/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/hyperparameter_search"
__C.UQ.HYPERPARAMETER_SEARCH.NUM_BATCHES = 1
__C.UQ.HYPERPARAMETER_SEARCH.ENSEMBLE_SIZE = 5
__C.UQ.HYPERPARAMETER_SEARCH.NOISE_SCALES = [1e8]
__C.UQ.HYPERPARAMETER_SEARCH.START_TIME = "20220101"
__C.UQ.HYPERPARAMETER_SEARCH.END_TIME = "20221231"
__C.UQ.HYPERPARAMETER_SEARCH.FREQUENCY = "24h"
__C.UQ.HYPERPARAMETER_SEARCH.PERTURBATION_TYPE = "perlin"  # "gaussian", "perlin", "rfp"
__C.UQ.HYPERPARAMETER_SEARCH.USE_WINDPARK_INDICES = False
