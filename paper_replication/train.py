# =============================================================
# 🧠 BRAIN TUMOR CLASSIFICATION — TRAINING SCRIPT
# Paper: "Brain Tumor Classification in MRI: Insights From
#         LIME and Grad-CAM Explainable AI Techniques"
# =============================================================

import os
import random
import warnings
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
warnings.filterwarnings('ignore')

from .config import (
    SEED, BATCH_SIZE, EPOCHS, PHASE1_EPOCHS,
    EARLY_STOP_MONITOR, EARLY_STOP_PATIENCE,
    EARLY_STOP_DELTA, RESTORE_BEST_WEIGHTS,
    REDUCE_LR_FACTOR, REDUCE_LR_PATIENCE, REDUCE_LR_MIN_LR,
    OUTPUT_DIR, MODEL_NAMES, PAPER_TARGETS,
)
from .data_preprocessing import set_seeds, get_generators
from .models.vgg16_model import build_vgg16_model, get_vgg16_fine_tune_model
from .models.resnet50_model import build_resnet50_model, get_resnet50_fine_tune_model
from .models.efficientnet_model import (
    build_efficientnetb0_model, get_efficientnetb0_fine_tune_model,
)


# ─────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────

def make_callbacks(model_name: str,
                   output_dir: str = OUTPUT_DIR,
                   phase: int = 1) -> list:
    """
    Build the standard callback stack for one training phase.

    Callbacks
    ---------
    • ModelCheckpoint  — saves best weights (val_loss)
    • EarlyStopping    — patience=20, monitor=val_loss (paper Table 5)
    • ReduceLROnPlateau— halves LR when val_loss plateaus (fine-tuning aid)

    Parameters
    ----------
    model_name : 'vgg16' | 'resnet50' | 'efficientnetb0'
    output_dir : directory for saved model files
    phase      : 1 (frozen) or 2 (fine-tune)

    Returns
    -------
    list of tf.keras.callbacks
    """
    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(output_dir,
                             f"{model_name}_phase{phase}_best.keras")

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath          = ckpt_path,
        monitor           = EARLY_STOP_MONITOR,
        save_best_only    = True,
        restore_best_weights = False,
        verbose           = 1,
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor           = EARLY_STOP_MONITOR,
        patience          = EARLY_STOP_PATIENCE,
        min_delta         = EARLY_STOP_DELTA,
        restore_best_weights = RESTORE_BEST_WEIGHTS,
        verbose           = 1,
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor  = EARLY_STOP_MONITOR,
        factor   = REDUCE_LR_FACTOR,
        patience = REDUCE_LR_PATIENCE,
        min_lr   = REDUCE_LR_MIN_LR,
        verbose  = 1,
    )

    return [checkpoint, early_stop, reduce_lr]


# ─────────────────────────────────────────────
# PLOT TRAINING CURVES
# ─────────────────────────────────────────────

def plot_training_curves(history_phase1,
                         history_phase2,
                         model_name: str,
                         output_dir: str = OUTPUT_DIR) -> None:
    """
    Combine Phase-1 and Phase-2 history into a single training-curve figure
    with accuracy and loss subplots.  Saves as PNG.

    Parameters
    ----------
    history_phase1 : tf.keras.callbacks.History from Phase-1
    history_phase2 : tf.keras.callbacks.History from Phase-2 (or None)
    model_name     : used for title and filename
    output_dir     : directory to save the figure
    """
    os.makedirs(output_dir, exist_ok=True)

    def _concat(key):
        h1 = history_phase1.history.get(key, [])
        h2 = (history_phase2.history.get(key, [])
               if history_phase2 is not None else [])
        return h1 + h2

    acc      = _concat('accuracy')
    val_acc  = _concat('val_accuracy')
    loss     = _concat('loss')
    val_loss = _concat('val_loss')

    epochs_range = range(1, len(acc) + 1)
    phase1_end   = len(history_phase1.history.get('accuracy', []))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{model_name.upper()} — Training Curves', fontsize=14, y=1.01)

    # — Accuracy subplot —
    axes[0].plot(epochs_range, acc,     label='Train Accuracy',      linewidth=2)
    axes[0].plot(epochs_range, val_acc, label='Validation Accuracy',  linewidth=2)
    if history_phase2 is not None and phase1_end > 0:
        axes[0].axvline(phase1_end, color='grey', linestyle='--',
                        label='Fine-tune starts', linewidth=1.2)
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    # — Loss subplot —
    axes[1].plot(epochs_range, loss,     label='Train Loss',      linewidth=2)
    axes[1].plot(epochs_range, val_loss, label='Validation Loss',  linewidth=2)
    if history_phase2 is not None and phase1_end > 0:
        axes[1].axvline(phase1_end, color='grey', linestyle='--',
                        label='Fine-tune starts', linewidth=1.2)
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{model_name}_training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 Training curves saved: {save_path}")


# ─────────────────────────────────────────────
# TRAIN ONE MODEL
# ─────────────────────────────────────────────

def train_model(model_name: str,
                train_gen,
                val_gen,
                output_dir: str = OUTPUT_DIR,
                phase1_epochs: int = PHASE1_EPOCHS,
                total_epochs: int = EPOCHS) -> tuple:
    """
    Two-phase training for one model:

    Phase 1 — warm-up with frozen base
        Train the classification head while the pre-trained
        base layers are fully frozen.  Runs for *phase1_epochs*
        or until early stopping triggers.

    Phase 2 — fine-tuning with unfrozen top layers
        Unfreeze the top convolutional stage(s) and continue
        training with a 10× lower learning rate for up to
        (total_epochs - phase1_epochs) more epochs, with early
        stopping again.

    Parameters
    ----------
    model_name    : 'vgg16' | 'resnet50' | 'efficientnetb0'
    train_gen     : training ImageDataGenerator
    val_gen       : validation ImageDataGenerator
    output_dir    : directory for checkpoints and plots
    phase1_epochs : warm-up epochs for frozen base
    total_epochs  : maximum total epochs including fine-tune

    Returns
    -------
    (model, history_phase1, history_phase2)
    """
    print("\n" + "=" * 60)
    print(f"  🚀 Training: {model_name.upper()}")
    print("=" * 60)

    # — Build Phase-1 model —
    build_fn = {
        'vgg16':          build_vgg16_model,
        'resnet50':       build_resnet50_model,
        'efficientnetb0': build_efficientnetb0_model,
    }[model_name]
    model = build_fn()
    model.summary(line_length=90)

    # — Phase 1: frozen base —
    print(f"\n  📌 Phase 1: training classification head "
          f"(frozen base, max {phase1_epochs} epochs) …")
    cb_p1 = make_callbacks(model_name, output_dir, phase=1)
    history_p1 = model.fit(
        train_gen,
        epochs          = phase1_epochs,
        validation_data = val_gen,
        callbacks       = cb_p1,
        verbose         = 1,
    )

    # — Phase 2: fine-tuning —
    fine_tune_epochs = total_epochs - len(history_p1.history['accuracy'])
    print(f"\n  📌 Phase 2: fine-tuning top layers "
          f"(max {fine_tune_epochs} more epochs) …")

    fine_tune_fn = {
        'vgg16':          get_vgg16_fine_tune_model,
        'resnet50':       get_resnet50_fine_tune_model,
        'efficientnetb0': get_efficientnetb0_fine_tune_model,
    }[model_name]
    model = fine_tune_fn(model)

    cb_p2 = make_callbacks(model_name, output_dir, phase=2)
    history_p2 = model.fit(
        train_gen,
        epochs          = fine_tune_epochs,
        validation_data = val_gen,
        callbacks       = cb_p2,
        verbose         = 1,
    )

    # — Save final model —
    save_path = os.path.join(output_dir, f"{model_name}_final.keras")
    model.save(save_path)
    print(f"\n  💾 Model saved: {save_path}")

    # — Plot training curves —
    plot_training_curves(history_p1, history_p2, model_name, output_dir)

    # — Quick summary —
    best_val_acc = max(
        history_p1.history['val_accuracy'] +
        history_p2.history.get('val_accuracy', [])
    )
    paper_target = PAPER_TARGETS[model_name]['overall']
    total_epochs_run = (len(history_p1.history['accuracy']) +
                        len(history_p2.history.get('accuracy', [])))
    print(f"\n  ✅ {model_name.upper()} complete:")
    print(f"      Total epochs     : {total_epochs_run}")
    print(f"      Best val accuracy: {best_val_acc * 100:.2f}%")
    print(f"      Paper target     : {paper_target:.2f}%")

    return model, history_p1, history_p2


# ─────────────────────────────────────────────
# TRAIN ALL MODELS
# ─────────────────────────────────────────────

def train_all(train_dir: str | None = None,
              test_dir:  str | None = None,
              output_dir: str = OUTPUT_DIR,
              models_to_train: list | None = None) -> dict:
    """
    Train all three models end-to-end.

    Parameters
    ----------
    train_dir       : path to Training folder (auto-detected if None)
    test_dir        : path to Testing  folder (auto-detected if None)
    output_dir      : output directory for models and plots
    models_to_train : list of model names to train; defaults to all three

    Returns
    -------
    dict mapping model name → (model, history_p1, history_p2)
    """
    set_seeds(SEED)

    if models_to_train is None:
        models_to_train = MODEL_NAMES

    train_gen, val_gen, _ = get_generators(
        train_dir  = train_dir,
        test_dir   = test_dir,
        batch_size = BATCH_SIZE,
        seed       = SEED,
    )

    results = {}
    for model_name in models_to_train:
        model, h1, h2 = train_model(
            model_name  = model_name,
            train_gen   = train_gen,
            val_gen     = val_gen,
            output_dir  = output_dir,
        )
        results[model_name] = (model, h1, h2)

    print("\n" + "=" * 60)
    print("  🎉 All models trained successfully!")
    print("=" * 60)
    return results


# ─────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train brain tumor classification models (paper replication)')
    parser.add_argument('--train_dir', default=None,
                        help='Path to Training dataset folder')
    parser.add_argument('--test_dir',  default=None,
                        help='Path to Testing dataset folder')
    parser.add_argument('--output_dir', default=OUTPUT_DIR,
                        help='Directory for outputs (models, plots)')
    parser.add_argument('--models', nargs='+', default=MODEL_NAMES,
                        choices=MODEL_NAMES,
                        help='Which models to train')
    args = parser.parse_args()

    train_all(
        train_dir       = args.train_dir,
        test_dir        = args.test_dir,
        output_dir      = args.output_dir,
        models_to_train = args.models,
    )
