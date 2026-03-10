# =============================================================
# 🧠 BRAIN TUMOR CLASSIFICATION — EVALUATION SCRIPT
# Paper: "Brain Tumor Classification in MRI: Insights From
#         LIME and Grad-CAM Explainable AI Techniques"
# =============================================================

import os
import argparse
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
)
from scipy.stats import kruskal

from .config import (
    CLASS_NAMES, NUM_CLASSES, OUTPUT_DIR, BATCH_SIZE,
    MODEL_NAMES, PAPER_TARGETS,
)
from .data_preprocessing import get_test_generator


# ─────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────

def predict(model: tf.keras.Model,
            test_gen,
            batch_size: int = BATCH_SIZE) -> tuple:
    """
    Run inference on the test generator.

    Returns
    -------
    (y_true, y_pred)  — 1-D integer arrays of true and predicted class indices
    """
    test_gen.reset()
    steps = int(np.ceil(test_gen.samples / batch_size))
    probs = model.predict(test_gen, steps=steps, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = test_gen.classes[:len(y_pred)]
    return y_true, y_pred


# ─────────────────────────────────────────────
# PER-CLASS ACCURACY
# ─────────────────────────────────────────────

def per_class_accuracy(y_true: np.ndarray,
                       y_pred: np.ndarray,
                       class_names: list = CLASS_NAMES) -> dict:
    """
    Compute per-class accuracy.

    Parameters
    ----------
    y_true, y_pred : 1-D integer arrays

    Returns
    -------
    dict  {class_name: accuracy_float (0-1)}
    """
    accs = {}
    for idx, name in enumerate(class_names):
        mask = y_true == idx
        if mask.sum() == 0:
            accs[name] = float('nan')
        else:
            accs[name] = accuracy_score(y_true[mask], y_pred[mask])
    return accs


# ─────────────────────────────────────────────
# CONFUSION MATRIX PLOT
# ─────────────────────────────────────────────

def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          model_name: str,
                          output_dir: str = OUTPUT_DIR,
                          class_names: list = CLASS_NAMES) -> None:
    """
    Save a heatmap-style confusion matrix plot.

    Parameters
    ----------
    y_true, y_pred : 1-D integer arrays
    model_name     : used for title and filename
    output_dir     : directory to save the figure
    class_names    : class labels for axes
    """
    os.makedirs(output_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=0.5, linecolor='lightgrey')
    ax.set_title(f'{model_name.upper()} — Confusion Matrix', fontsize=13)
    ax.set_ylabel('True Label',      fontsize=11)
    ax.set_xlabel('Predicted Label', fontsize=11)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    save_path = os.path.join(output_dir, f"{model_name}_confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 Confusion matrix saved: {save_path}")


# ─────────────────────────────────────────────
# FULL METRICS REPORT
# ─────────────────────────────────────────────

def evaluate_model(model: tf.keras.Model,
                   test_gen,
                   model_name: str,
                   output_dir: str = OUTPUT_DIR) -> dict:
    """
    Evaluate a trained model on the test set and return a metrics dict.

    Computes
    --------
    • Overall accuracy
    • Per-class accuracy (paper Table 6)
    • Precision, Recall, F1-Score (macro & per-class)
    • Saves confusion matrix heatmap

    Parameters
    ----------
    model      : trained Keras model
    test_gen   : test ImageDataGenerator
    model_name : 'vgg16' | 'resnet50' | 'efficientnetb0'
    output_dir : directory for plots

    Returns
    -------
    dict with all metrics
    """
    print(f"\n  🔍 Evaluating: {model_name.upper()} …")
    y_true, y_pred = predict(model, test_gen)

    overall_acc = accuracy_score(y_true, y_pred)
    cls_accs    = per_class_accuracy(y_true, y_pred)
    report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )

    # Macro scores
    macro_prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_rec  = recall_score   (y_true, y_pred, average='macro', zero_division=0)
    macro_f1   = f1_score       (y_true, y_pred, average='macro', zero_division=0)

    # Print summary
    paper_target = PAPER_TARGETS.get(model_name, {}).get('overall', 'N/A')
    print(f"\n  ─── {model_name.upper()} Results ───")
    print(f"  Overall Accuracy : {overall_acc * 100:.2f}%  "
          f"(paper target: {paper_target}%)")
    print(f"  Macro Precision  : {macro_prec * 100:.2f}%")
    print(f"  Macro Recall     : {macro_rec  * 100:.2f}%")
    print(f"  Macro F1-Score   : {macro_f1   * 100:.2f}%")
    print("\n  Per-Class Accuracy:")
    for cls, acc in cls_accs.items():
        paper_cls = PAPER_TARGETS.get(model_name, {}) \
                                 .get('per_class', {}) \
                                 .get(cls, 'N/A')
        print(f"      {cls:12s}: {acc * 100:6.2f}%  (paper: {paper_cls}%)")

    print("\n  Full Classification Report:")
    print(classification_report(y_true, y_pred,
                                 target_names=CLASS_NAMES,
                                 zero_division=0))

    # Confusion matrix
    plot_confusion_matrix(y_true, y_pred, model_name, output_dir)

    return {
        'model_name'     : model_name,
        'overall_acc'    : overall_acc,
        'cls_accs'       : cls_accs,
        'macro_precision': macro_prec,
        'macro_recall'   : macro_rec,
        'macro_f1'       : macro_f1,
        'report'         : report_dict,
        'y_true'         : y_true,
        'y_pred'         : y_pred,
    }


# ─────────────────────────────────────────────
# COMPARATIVE BAR CHART
# ─────────────────────────────────────────────

def plot_model_comparison(metrics_list: list,
                          output_dir: str = OUTPUT_DIR) -> None:
    """
    Plot a grouped bar chart comparing overall and per-class accuracy
    across all three models.

    Parameters
    ----------
    metrics_list : list of dicts returned by evaluate_model()
    output_dir   : directory to save the figure
    """
    os.makedirs(output_dir, exist_ok=True)

    model_names  = [m['model_name'].upper() for m in metrics_list]
    overall_accs = [m['overall_acc'] * 100 for m in metrics_list]
    class_accs   = {
        cls: [m['cls_accs'].get(cls, 0) * 100 for m in metrics_list]
        for cls in CLASS_NAMES
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Model Comparison — Brain Tumor Classification',
                 fontsize=14, y=1.01)

    # — Overall accuracy —
    bars = axes[0].bar(model_names, overall_accs,
                       color=['#4C72B0', '#DD8452', '#55A868'],
                       edgecolor='white', linewidth=1.2)
    axes[0].bar_label(bars, fmt='%.2f%%', padding=3, fontsize=10)
    axes[0].set_title('Overall Accuracy (%)')
    axes[0].set_ylim(85, 102)
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].grid(axis='y', alpha=0.4)

    # — Per-class accuracy —
    x         = np.arange(len(CLASS_NAMES))
    n_models  = len(metrics_list)
    bar_width = 0.22
    colours   = ['#4C72B0', '#DD8452', '#55A868']
    for i, (m_name, accs) in enumerate(
            zip(model_names,
                [[m['cls_accs'].get(c, 0) * 100 for c in CLASS_NAMES]
                 for m in metrics_list])):
        offset = (i - n_models / 2 + 0.5) * bar_width
        b = axes[1].bar(x + offset, accs, bar_width,
                        label=m_name, color=colours[i],
                        edgecolor='white', linewidth=0.8)
        axes[1].bar_label(b, fmt='%.1f', padding=2, fontsize=7)

    axes[1].set_title('Per-Class Accuracy (%)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([c.capitalize() for c in CLASS_NAMES])
    axes[1].set_ylim(75, 108)
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.4)

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  💾 Model comparison chart saved: {save_path}")


# ─────────────────────────────────────────────
# KRUSKAL-WALLIS STATISTICAL TEST
# ─────────────────────────────────────────────

def kruskal_wallis_test(metrics_list: list) -> dict:
    """
    Perform the Kruskal-Wallis H-test across per-class accuracies
    of all models (paper section IV statistical comparison).

    Paper reports H=7.88, p=0.019.

    Parameters
    ----------
    metrics_list : list of dicts returned by evaluate_model()

    Returns
    -------
    dict with 'statistic' and 'pvalue'
    """
    groups = [
        list(m['cls_accs'].values()) for m in metrics_list
    ]
    if len(groups) < 2:
        print("  ⚠️  Need ≥2 models for Kruskal-Wallis test.")
        return {}

    h_stat, p_val = kruskal(*groups)
    sig = '(significant at α=0.05)' if p_val < 0.05 else '(not significant)'
    print(f"\n  📊 Kruskal-Wallis Test: H = {h_stat:.4f}, p = {p_val:.4f}  {sig}")
    print(f"     Paper reference   : H = 7.88,   p = 0.019")
    return {'statistic': h_stat, 'pvalue': p_val}


# ─────────────────────────────────────────────
# EVALUATE ALL MODELS
# ─────────────────────────────────────────────

def evaluate_all(model_paths: dict,
                 test_dir: str | None = None,
                 output_dir: str = OUTPUT_DIR) -> list:
    """
    Load saved models and evaluate each one on the test set.

    Parameters
    ----------
    model_paths : dict  {model_name: path_to_saved_model}
    test_dir    : path to Testing folder (auto-detected if None)
    output_dir  : directory for outputs (plots, results)

    Returns
    -------
    list of metrics dicts (one per model)
    """
    os.makedirs(output_dir, exist_ok=True)

    test_gen = get_test_generator(test_dir=test_dir)
    all_metrics = []

    for model_name, model_path in model_paths.items():
        print(f"\n  📂 Loading model: {model_path}")
        model = tf.keras.models.load_model(model_path)
        metrics = evaluate_model(model, test_gen, model_name, output_dir)
        all_metrics.append(metrics)

    if len(all_metrics) >= 2:
        plot_model_comparison(all_metrics, output_dir)
        kruskal_wallis_test(all_metrics)

    return all_metrics


# ─────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Evaluate brain tumor classification models (paper replication)')
    parser.add_argument('--test_dir', default=None,
                        help='Path to Testing dataset folder')
    parser.add_argument('--output_dir', default=OUTPUT_DIR,
                        help='Directory for outputs (plots, results)')
    parser.add_argument('--vgg16',    default=None,
                        help='Path to saved VGG16 model (.keras/.h5)')
    parser.add_argument('--resnet50', default=None,
                        help='Path to saved ResNet50 model (.keras/.h5)')
    parser.add_argument('--efficientnetb0', default=None,
                        help='Path to saved EfficientNetB0 model (.keras/.h5)')
    args = parser.parse_args()

    model_paths = {}
    if args.vgg16:
        model_paths['vgg16'] = args.vgg16
    if args.resnet50:
        model_paths['resnet50'] = args.resnet50
    if args.efficientnetb0:
        model_paths['efficientnetb0'] = args.efficientnetb0

    if not model_paths:
        # Auto-detect from output dir
        for name in MODEL_NAMES:
            p = os.path.join(args.output_dir, f"{name}_final.keras")
            if os.path.exists(p):
                model_paths[name] = p
            else:
                p2 = os.path.join(args.output_dir, f"{name}_final.h5")
                if os.path.exists(p2):
                    model_paths[name] = p2

    if not model_paths:
        print("  ❌ No model paths provided or found. "
              "Run train.py first or pass --vgg16 / --resnet50 / --efficientnetb0")
    else:
        evaluate_all(model_paths, args.test_dir, args.output_dir)
