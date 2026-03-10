# Brain Tumor Classification — Paper Replication

> **IEEE Paper**: *Brain Tumor Classification in MRI: Insights From LIME and Grad-CAM Explainable AI Techniques*  
> **IEEE Document**: 11330252

---

## Overview

This directory contains a complete replication of the classification pipeline described in the IEEE paper.  
Three CNN architectures are trained with transfer learning (ImageNet weights) on the Kaggle Brain Tumor MRI dataset to classify MRI images into four categories: **Glioma, Meningioma, No Tumor, Pituitary**.

### Target Accuracies (Early Stopping Runs)

| Model | Overall | Glioma | Meningioma | No Tumor | Pituitary |
|---|---|---|---|---|---|
| **VGG16** | 98.78% | 98.00% | 98.04% | 100.00% | 98.67% |
| **ResNet50** | 98.25% | 95.00% | 98.69% | 99.75% | 99.00% |
| **EfficientNet-B0** | 95.58% | 95.00% | 89.22% | 98.02% | 99.33% |

---

## File Structure

```
paper_replication/
├── config.py                  # All configuration constants & hyperparameters
├── data_preprocessing.py      # Dataset loading, augmentation, generators
├── train.py                   # Training script (two-phase: frozen → fine-tune)
├── evaluate.py                # Evaluation: accuracy, F1, confusion matrices
├── train_and_evaluate.ipynb   # Self-contained Kaggle notebook
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── models/
    ├── __init__.py
    ├── vgg16_model.py          # VGG16 transfer learning model
    ├── resnet50_model.py       # ResNet50 transfer learning model
    └── efficientnet_model.py   # EfficientNet-B0 transfer learning model
```

---

## Dataset

**Kaggle Brain Tumor MRI Dataset** by Masoud Nickparvar  
- 7,023 MRI images across 4 classes  
- Combination of Br35H, SARTAJ Brain MRI, and Figshare datasets  
- Kaggle path: `/kaggle/input/brain-tumor-mri-dataset/`

| Class | Training | Validation (20%) |
|---|---|---|
| Glioma | 1,057 | 264 |
| Meningioma | ~1,139 | ~285 |
| No Tumor | ~1,197 | ~300 |
| Pituitary | ~1,152 | ~289 |

---

## Preprocessing Pipeline (Paper Section III-A, Table 3)

1. **Bilinear Interpolation Resizing**: All images → **224×224** pixels
2. **Min-Max Normalisation**: pixel values scaled to [0, 1] via `rescale=1/255`
3. **Data Augmentation** (training set ONLY):
   - Random rotation: ±15°
   - Brightness adjustment: [0.9, 1.1]
   - Random zoom: ±10%
   - Width shift: ±10%
   - Height shift: ±10%
4. **No augmentation** on validation/test sets

---

## Hyperparameters (Paper Table 5)

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 1×10⁻⁴ |
| Batch Size | 8 |
| Dropout Rate | 0.3 |
| Early Stopping | patience=20, monitor=val_loss |
| Max Epochs | 150 |

### Additional Fine-Tuning Hyperparameters (beyond paper)

| Parameter | Value | Purpose |
|---|---|---|
| Phase 1 warm-up | 20 epochs | Train head with frozen base |
| Fine-tune LR | 1×10⁻⁵ | Lower LR for top-layer fine-tuning |
| L2 regularisation | 1×10⁻⁴ | Prevent overfitting on Dense layers |
| Label smoothing | 0.10 | Prevent overconfidence |
| ReduceLROnPlateau | factor=0.5, patience=5 | Dynamic LR adjustment |

---

## Model Architectures

All three models share the same classification head:
```
Pre-trained Base (frozen in Phase 1)
    ↓
GlobalAveragePooling2D
    ↓
Dense(256, activation='relu', L2=1e-4)
    ↓
Dropout(0.3)
    ↓
Dense(4, activation='softmax')
```

### VGG16
- 13 convolutional layers with 3×3 filters, stride 1
- Max pooling 2×2 with stride 2
- Fine-tune: `block5_conv1` onwards (last convolutional block)

### ResNet50
- Skip connections / residual blocks (bottleneck: 1×1, 3×3, 1×1 convolutions)
- Fine-tune: `conv5_block1_1_conv` onwards (last residual stage)

### EfficientNet-B0
- Mobile Inverted Bottleneck Convolution (MBConv) blocks
- Squeeze-and-Excitation attention, Swish activations
- Compound scaling (baseline for B1–B7)
- Fine-tune: `block6a_expand_conv` onwards (last two MBConv stages)

---

## Two-Phase Training Strategy

```
Phase 1: Warm-up (frozen base, ~20 epochs)
  • Pre-trained base layers are FROZEN
  • Only the classification head learns
  • Prevents destroying ImageNet features early on

Phase 2: Fine-tuning (unfrozen top layers)
  • Top convolutional stage(s) unfrozen
  • BatchNormalization layers remain FROZEN
  • Lower learning rate (1e-5) prevents large weight updates
  • Early stopping (patience=20) prevents overfitting
```

---

## Running on Kaggle (Recommended)

1. Open `train_and_evaluate.ipynb` in a Kaggle notebook
2. Add the **Brain Tumor MRI Dataset** (`masoudnickparvar/brain-tumor-mri-dataset`) as input
3. Enable GPU accelerator
4. Run all cells

Outputs are saved to `/kaggle/working/paper_replication_outputs/`:
- `vgg16_final.keras`, `resnet50_final.keras`, `efficientnetb0_final.keras`
- `*_training_curves.png` (one per model)
- `*_confusion_matrix.png` (one per model)
- `model_comparison.png`

---

## Running Locally

### Setup

```bash
cd paper_replication
pip install -r requirements.txt
```

### Prepare Dataset

Download the dataset from Kaggle and place it at `../dataset/`:
```
dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

### Train All Models

```bash
# From the repository root
python -m paper_replication.train
# or specify custom paths
python -m paper_replication.train --train_dir /path/to/Training --test_dir /path/to/Testing
```

### Evaluate

```bash
python -m paper_replication.evaluate \
    --vgg16           outputs/vgg16_final.keras \
    --resnet50        outputs/resnet50_final.keras \
    --efficientnetb0  outputs/efficientnetb0_final.keras
```

---

## Evaluation Outputs

- **Per-class accuracy** for all 4 tumor types
- **Overall accuracy**
- **Precision, Recall, F1-Score** (per-class and macro)
- **Confusion matrix** heatmap (per model)
- **Training / validation curves** (accuracy + loss)
- **Comparative bar chart** across all three models
- **Kruskal-Wallis statistical test** (paper: H=7.88, p=0.019)

---

## Key Observations from the Paper

- All models achieve **near-100%** on the No Tumor class (easiest to distinguish)
- **Glioma vs Meningioma** is the hardest distinction due to shared visual features
- **VGG16** is the most consistent performer across all classes
- **ResNet50** shows more validation fluctuation but achieves high overall accuracy
- **EfficientNet-B0** is more compact (5.3M parameters) but slightly lower accuracy

---

## Reference

> *Brain Tumor Classification in MRI: Insights From LIME and Grad-CAM Explainable AI Techniques*  
> IEEE Document 11330252  
> Dataset: [Kaggle — Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar
