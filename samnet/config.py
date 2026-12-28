import os
from pathlib import Path
import torch

# Path Configuration
# Default dataset: Xenium FFPE Human Breast Cancer Rep1; switch DATA_DIR / ANNOTATION_PATH for others.
# SCST_* environment variables select inputs, model and output locations for command-line runs.
DATA_DIR = os.environ.get("SCST_DATA_DIR", r"./data/Xenium_FFPE_Human_Breast_Cancer_Rep1/outs")
CELLS_PATH = os.path.join(DATA_DIR, "cells.csv.gz")
EXPR_PATH = os.path.join(DATA_DIR, "cell_feature_matrix.h5")
ANNOTATION_PATH = os.environ.get("SCST_ANNO", r"./data/annotations/breast_cell_type_annotation_high_confidence.csv.gz")
TAR_PATH = os.environ.get("SCST_TAR_PATH", r"./data/GSE299886_RAW.tar")
SAMPLE_PATH = os.environ.get("SCST_SAMPLE_PREFIX", r"GSM9049384_Lung_Adenocarcinoma_TMA1_MERFISH_cellpose")
ANNO_FILE = os.environ.get("SCST_MERFISH_ANNO", r"./data/annotations/GSM9049384_MERFISH_cell_annotation.csv.gz")

# Random Seed
SEED = 42
# Select samnet, sgmp_G (archived robustness implementation), baseline, gat, graphsage, monet or gatv2.
EXP_MODE = os.environ.get("SCST_EXP_MODE", "samnet")

# Robustness Test
DATASET_TAG = os.environ.get("SCST_TAG", "Breast_Rep1")

# PCA
PCA_DIM = 64

# Graph
K_NEIGHBOR = int(os.environ.get("SCST_K", 8))
GEOMETRY_PERTURBATION = os.environ.get("SCST_GEOMETRY_PERTURBATION", "none")
if GEOMETRY_PERTURBATION not in ("none", "shuffle", "noise", "zero"):
    raise ValueError("SCST_GEOMETRY_PERTURBATION must be none, shuffle, noise or zero")
ABLATED_GEOMETRY = GEOMETRY_PERTURBATION != "none"

# SGMP Ablation
SGMP_MODE = os.environ.get("SCST_SGMP_MODE", "full")
if SGMP_MODE not in ("full","no_spatial_attention","no_geo_gate","no_residual"):
    raise ValueError("Unknown SCST_SGMP_MODE")

# ============ Dataset Split Settings (5-fold spatial-block CV) ============
# The main protocol is 5-fold spatial-block CV (graph.spatial_block_kfold_masks):
# one group of blocks is held out as test each round; the remaining blocks are split 8:1
# into train / val at block level, which prevents leakage between spatially adjacent cells.
# NOTE: 0.8 is the value actually used in the main experiments (verified fold by fold against
# kfold_npz: int(0.8/(0.8+0.1)*n_remaining_blocks)).
# Do not redefine TRAIN_RATIO here or at the end of the file: a duplicate silently overrides
# the value above and changes the fold split.
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.2
# spatial block split parameters
SPLIT_GRID_N = 8  # the tissue section is divided into an N x N grid and the split is applied to blocks

KFOLD_NPZ_OUT = Path(os.environ.get("SCST_SPLIT_OUT", f"./kfold_npz/{DATASET_TAG}"))
KFOLD_NPZ_OUT.mkdir(exist_ok=True,parents=True)

EXPORT_SCDEEPSORT_FILES = False             # whether to export scDeepSort raw csv.gz / celltype.csv
SPECIES = "human"
TISSUE = "Skin"
SCDEEP_ROOT = r"./external/scDeepSort"            # path to your scDeepSort project root


# Model
HIDDEN_DIM = 64
NUM_HEADS = 4
DROPOUT = 0.3

# learnable spatial attention coefficient
INIT_BETA = 1.0
# learnable geometry message coefficient
INIT_ETA = 1.0

# classifier
CLASSIFIER_DROPOUT = DROPOUT

# Training
LR = 5e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 100

# Scheduler
T_MAX = EPOCHS
ETA_MIN = 1e-5

# Early Stopping
EARLY_STOPPING = True
PATIENCE = 50

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Save
SAVE_PATH = os.environ.get("SCST_SAVE_PATH", "./samnet/results")

# Log
LOG_INTERVAL = 1
PRINT_MODEL = True

# Statistical Test
BOOTSTRAP_N = 1000          # number of bootstrap resamples
RANDOM_STATE_STAT = 42      # random seed for statistical tests
ALPHA = 0.05                # significance level
CORRECTION_METHOD = "bonferroni"  # multiple-comparison correction: bonferroni / fdr

# # ===== geometry-gate ablation: gaussian noise on coordinates =====
# COORD_NOISE_SIGMA = 5.0
# ENABLE_COORD_NOISE = True # master switch
