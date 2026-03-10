# =============================================================
# 🧠 BRAIN TUMOR CLASSIFICATION — CONFIGURATION
# Paper: "Brain Tumor Classification in MRI: Insights From
#         LIME and Grad-CAM Explainable AI Techniques"
# IEEE Document 11330252
# =============================================================

import os

# ─────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────
SEED = 42

# ─────────────────────────────────────────────
# DATASET PATHS
# ─────────────────────────────────────────────
# Kaggle paths (primary)
KAGGLE_DATASET_ROOT = "/kaggle/input/brain-tumor-mri-dataset"
KAGGLE_TRAIN_DIR    = os.path.join(KAGGLE_DATASET_ROOT, "Training")
KAGGLE_TEST_DIR     = os.path.join(KAGGLE_DATASET_ROOT, "Testing")

# Local paths (fallback for development)
LOCAL_DATASET_ROOT  = os.path.join(os.path.dirname(__file__), "..", "dataset")
LOCAL_TRAIN_DIR     = os.path.join(LOCAL_DATASET_ROOT, "Training")
LOCAL_TEST_DIR      = os.path.join(LOCAL_DATASET_ROOT, "Testing")

# Output directory for saved models, plots, and results
OUTPUT_DIR = "/kaggle/working/paper_replication_outputs"

# ─────────────────────────────────────────────
# DATA / PREPROCESSING HYPERPARAMETERS (from paper Table 3 & Section III-A)
# ─────────────────────────────────────────────
IMG_SIZE        = (224, 224)   # bilinear interpolation resize to 224×224
IMG_CHANNELS    = 3
INPUT_SHAPE     = IMG_SIZE + (IMG_CHANNELS,)  # (224, 224, 3)
NUM_CLASSES     = 4
CLASS_NAMES     = ['glioma', 'meningioma', 'notumor', 'pituitary']
VALIDATION_SPLIT = 0.20        # 80:20 train:val split

# ─────────────────────────────────────────────
# AUGMENTATION PARAMETERS (paper Section III-A, Table 3)
# Applied to TRAINING set ONLY
# ─────────────────────────────────────────────
ROTATION_RANGE       = 15      # ±15°
BRIGHTNESS_RANGE     = [0.9, 1.1]
ZOOM_RANGE           = 0.10    # ±10%
WIDTH_SHIFT_RANGE    = 0.10    # ±10%
HEIGHT_SHIFT_RANGE   = 0.10    # ±10%
FILL_MODE            = 'nearest'
RESCALE              = 1.0 / 255.0  # Min-Max Normalisation → [0, 1]

# ─────────────────────────────────────────────
# TRAINING HYPERPARAMETERS (paper Table 5)
# ─────────────────────────────────────────────
BATCH_SIZE           = 8
EPOCHS               = 150
LEARNING_RATE        = 1e-4     # Adam initial lr
DROPOUT_RATE         = 0.30

# Early Stopping (paper Table 5)
EARLY_STOP_MONITOR   = 'val_loss'
EARLY_STOP_PATIENCE  = 20
EARLY_STOP_DELTA     = 0.0
RESTORE_BEST_WEIGHTS = True

# ─────────────────────────────────────────────
# FINE-TUNING HYPERPARAMETERS (beyond paper — prevents overfitting)
# ─────────────────────────────────────────────
PHASE1_EPOCHS        = 20      # frozen-base warm-up phase
FINE_TUNE_LR         = 1e-5    # lower lr for fine-tuning phase
L2_REG               = 1e-4    # L2 regularisation on Dense layers
LABEL_SMOOTHING      = 0.10    # label smoothing

# ReduceLROnPlateau (fine-tuning aid)
REDUCE_LR_FACTOR     = 0.5
REDUCE_LR_PATIENCE   = 5
REDUCE_LR_MIN_LR     = 1e-7

# ─────────────────────────────────────────────
# MODEL IDENTIFIERS
# ─────────────────────────────────────────────
MODEL_NAMES = ['vgg16', 'resnet50', 'efficientnetb0']

# ─────────────────────────────────────────────
# PAPER ACCURACY TARGETS (for reference / reporting)
# ─────────────────────────────────────────────
PAPER_TARGETS = {
    'vgg16': {
        'overall': 98.78,
        'per_class': {'glioma': 98.00, 'meningioma': 98.04,
                      'notumor': 100.00, 'pituitary': 98.67},
        'early_stop_epoch': 48,
    },
    'resnet50': {
        'overall': 98.25,
        'per_class': {'glioma': 95.00, 'meningioma': 98.69,
                      'notumor': 99.75, 'pituitary': 99.00},
        'early_stop_epoch': 61,
    },
    'efficientnetb0': {
        'overall': 95.58,
        'per_class': {'glioma': 95.00, 'meningioma': 89.22,
                      'notumor': 98.02, 'pituitary': 99.33},
        'early_stop_epoch': 143,
    },
}
