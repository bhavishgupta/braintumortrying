# =============================================================
# 🧠 VGG16 — TRANSFER LEARNING MODEL
# Paper: "Brain Tumor Classification in MRI: Insights From
#         LIME and Grad-CAM Explainable AI Techniques"
# Target: 98.78% overall accuracy (early-stop at 48 epochs)
# =============================================================

import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import regularizers

from ..config import (
    INPUT_SHAPE, NUM_CLASSES, LEARNING_RATE, DROPOUT_RATE,
    FINE_TUNE_LR, L2_REG, LABEL_SMOOTHING,
)


# ─────────────────────────────────────────────
# PHASE 1: Frozen base — classification head only
# ─────────────────────────────────────────────

def build_vgg16_model(input_shape: tuple = INPUT_SHAPE,
                      num_classes: int = NUM_CLASSES,
                      dropout_rate: float = DROPOUT_RATE,
                      learning_rate: float = LEARNING_RATE,
                      l2_reg: float = L2_REG,
                      label_smoothing: float = LABEL_SMOOTHING) -> Model:
    """
    Build VGG16 transfer learning model with frozen ImageNet weights.

    Architecture (paper Section III-B):
      • VGG16 base (13 conv layers, 3×3 filters, max-pool 2×2 stride 2)
        — weights frozen during Phase 1
      • GlobalAveragePooling2D   (replaces flat VGG head for efficiency)
      • Dense(256, relu) + Dropout(0.3)
      • Dense(4, softmax)

    The paper uses Adam (lr=1e-4) and categorical_crossentropy.
    Label smoothing (0.1) is added to prevent overconfidence.

    Parameters
    ----------
    input_shape    : (H, W, C), default (224, 224, 3)
    num_classes    : 4
    dropout_rate   : 0.30 (paper Table 5)
    learning_rate  : 1e-4 (paper Table 5)
    l2_reg         : 1e-4 L2 regularisation on Dense layers
    label_smoothing: 0.10

    Returns
    -------
    Compiled Keras Model ready for Phase-1 training.
    """
    inputs   = Input(shape=input_shape)
    base     = VGG16(weights='imagenet', include_top=False, input_tensor=inputs)
    base.trainable = False   # freeze all base layers in Phase 1

    x = base.output
    x = GlobalAveragePooling2D(name='gap')(x)
    x = Dense(256, activation='relu',
               kernel_regularizer=regularizers.l2(l2_reg),
               name='fc_256')(x)
    x = Dropout(dropout_rate, name='dropout')(x)
    outputs = Dense(num_classes, activation='softmax', name='predictions')(x)

    model = Model(inputs=inputs, outputs=outputs, name='VGG16_BrainTumor')

    model.compile(
        optimizer = Adam(learning_rate=learning_rate),
        loss      = tf.keras.losses.CategoricalCrossentropy(
                        label_smoothing=label_smoothing),
        metrics   = ['accuracy'],
    )
    return model


# ─────────────────────────────────────────────
# PHASE 2: Unfreeze top layers — fine-tuning
# ─────────────────────────────────────────────

def get_vgg16_fine_tune_model(model: Model,
                               unfreeze_from_layer: str = 'block5_conv1',
                               fine_tune_lr: float = FINE_TUNE_LR,
                               label_smoothing: float = LABEL_SMOOTHING) -> Model:
    """
    Unfreeze the top convolutional block of VGG16 and recompile
    with a lower learning rate for fine-tuning (Phase 2).

    Keeps BatchNormalization layers frozen to preserve stable
    running statistics.

    Parameters
    ----------
    model             : Phase-1 trained model
    unfreeze_from_layer: name of the first layer to unfreeze
                         (default: 'block5_conv1' — last VGG block)
    fine_tune_lr      : 1e-5

    Returns
    -------
    Recompiled model for Phase-2 fine-tuning.
    """
    base_model = model.get_layer('vgg16')
    base_model.trainable = True

    # Freeze all layers BEFORE unfreeze_from_layer
    trainable = False
    for layer in base_model.layers:
        if layer.name == unfreeze_from_layer:
            trainable = True
        # Keep BatchNorm frozen during fine-tuning
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = trainable

    model.compile(
        optimizer = Adam(learning_rate=fine_tune_lr),
        loss      = tf.keras.losses.CategoricalCrossentropy(
                        label_smoothing=label_smoothing),
        metrics   = ['accuracy'],
    )
    print(f"  ✅ VGG16 fine-tune: layers from '{unfreeze_from_layer}' unfrozen, "
          f"lr={fine_tune_lr}")
    return model
