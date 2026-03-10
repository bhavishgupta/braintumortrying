# =============================================================
# 🧠 BRAIN TUMOR CLASSIFICATION — DATA PREPROCESSING
# Paper: "Brain Tumor Classification in MRI: Insights From
#         LIME and Grad-CAM Explainable AI Techniques"
# =============================================================

import os
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from .config import (
    SEED, IMG_SIZE, BATCH_SIZE,
    KAGGLE_TRAIN_DIR, KAGGLE_TEST_DIR,
    LOCAL_TRAIN_DIR, LOCAL_TEST_DIR,
    VALIDATION_SPLIT,
    ROTATION_RANGE, BRIGHTNESS_RANGE, ZOOM_RANGE,
    WIDTH_SHIFT_RANGE, HEIGHT_SHIFT_RANGE, FILL_MODE, RESCALE,
    CLASS_NAMES,
)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def set_seeds(seed: int = SEED) -> None:
    """Set all random seeds for reproducibility."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def resolve_paths(train_dir: str | None = None, test_dir: str | None = None):
    """
    Resolve dataset directories.  Kaggle paths take priority;
    falls back to local paths if Kaggle root does not exist.

    Parameters
    ----------
    train_dir, test_dir : str | None
        Override paths (optional).

    Returns
    -------
    (train_dir, test_dir) as strings.
    """
    if train_dir is None:
        train_dir = KAGGLE_TRAIN_DIR if os.path.exists(KAGGLE_TRAIN_DIR) else LOCAL_TRAIN_DIR
    if test_dir is None:
        test_dir = KAGGLE_TEST_DIR if os.path.exists(KAGGLE_TEST_DIR) else LOCAL_TEST_DIR
    return train_dir, test_dir


# ─────────────────────────────────────────────
# IMAGE DATA GENERATORS
# ─────────────────────────────────────────────

def get_train_datagen() -> ImageDataGenerator:
    """
    Training-set generator with augmentations EXACTLY as in the paper
    (Section III-A, Table 3):
      • Random rotation  ±15°
      • Brightness adjustment  0.9–1.1
      • Random zoom  ±10%
      • Width / height shift  ±10%
      • Bilinear interpolation resize handled by flow_from_directory
      • Min-Max normalisation (rescale=1/255)
      • 20% held out as validation via validation_split
    """
    return ImageDataGenerator(
        rescale           = RESCALE,
        rotation_range    = ROTATION_RANGE,
        brightness_range  = BRIGHTNESS_RANGE,
        zoom_range        = ZOOM_RANGE,
        width_shift_range = WIDTH_SHIFT_RANGE,
        height_shift_range= HEIGHT_SHIFT_RANGE,
        fill_mode         = FILL_MODE,
        validation_split  = VALIDATION_SPLIT,
    )


def get_val_test_datagen() -> ImageDataGenerator:
    """
    Validation / test-set generator — normalisation ONLY, NO augmentation
    (paper Section III-A: test set not augmented).
    """
    return ImageDataGenerator(rescale=RESCALE)


# ─────────────────────────────────────────────
# FLOW FROM DIRECTORY
# ─────────────────────────────────────────────

def get_generators(train_dir: str | None = None,
                   test_dir:  str | None = None,
                   batch_size: int = BATCH_SIZE,
                   img_size: tuple = IMG_SIZE,
                   seed: int = SEED):
    """
    Build and return (train_gen, val_gen, test_gen).

    All images are resized to *img_size* using bilinear interpolation
    (Keras default for flow_from_directory).
    The train/validation split (80:20) uses the same source directory,
    controlled by the ``subset`` argument.

    Parameters
    ----------
    train_dir  : path to the Training folder (Kaggle/local auto-detected)
    test_dir   : path to the Testing  folder (Kaggle/local auto-detected)
    batch_size : mini-batch size (paper: 8)
    img_size   : target image size (paper: 224×224)
    seed       : random seed for reproducibility

    Returns
    -------
    train_gen, val_gen, test_gen  — Keras DirectoryIterator objects
    """
    train_dir, test_dir = resolve_paths(train_dir, test_dir)

    train_datagen    = get_train_datagen()
    val_test_datagen = get_val_test_datagen()

    common_kwargs = dict(
        target_size  = img_size,
        batch_size   = batch_size,
        class_mode   = 'categorical',
        classes      = CLASS_NAMES,
        interpolation= 'bilinear',
        seed         = seed,
    )

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        subset = 'training',
        shuffle = True,
        **common_kwargs,
    )

    val_gen = train_datagen.flow_from_directory(
        train_dir,
        subset  = 'validation',
        shuffle = False,
        **common_kwargs,
    )

    test_gen = val_test_datagen.flow_from_directory(
        test_dir,
        shuffle = False,
        **common_kwargs,
    )

    _print_split_summary(train_gen, val_gen, test_gen)
    return train_gen, val_gen, test_gen


def get_test_generator(test_dir: str | None = None,
                       batch_size: int = BATCH_SIZE,
                       img_size: tuple = IMG_SIZE) -> object:
    """
    Convenience function to create only the test generator.
    Useful for standalone evaluation runs.
    """
    _, test_dir = resolve_paths(test_dir=test_dir)
    datagen = get_val_test_datagen()
    test_gen = datagen.flow_from_directory(
        test_dir,
        target_size   = img_size,
        batch_size    = batch_size,
        class_mode    = 'categorical',
        classes       = CLASS_NAMES,
        interpolation = 'bilinear',
        shuffle       = False,
    )
    return test_gen


# ─────────────────────────────────────────────
# UTILITY — PRINT SPLIT SUMMARY
# ─────────────────────────────────────────────

def _print_split_summary(train_gen, val_gen, test_gen) -> None:
    print("\n" + "=" * 55)
    print("  📊 DATASET SPLIT SUMMARY")
    print("=" * 55)
    print(f"  Train samples      : {train_gen.samples}")
    print(f"  Validation samples : {val_gen.samples}")
    print(f"  Test samples       : {test_gen.samples}")
    print(f"  Classes            : {CLASS_NAMES}")
    print(f"  Class indices      : {train_gen.class_indices}")
    print(f"  Image size         : {IMG_SIZE}")
    print(f"  Batch size         : {train_gen.batch_size}")
    print("=" * 55 + "\n")


def print_class_distribution(generator, label: str = "Set") -> None:
    """Print per-class image counts for a given generator."""
    labels = generator.classes
    print(f"\n  📂 {label} class distribution:")
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        count = np.sum(labels == cls_idx)
        print(f"      {cls_name:12s}: {count} images")
