# =============================================================
# 🧠 ResNet50 — TRANSFER LEARNING MODEL
# Paper: "Brain Tumor Classification in MRI: Insights From
#         LIME and Grad-CAM Explainable AI Techniques"
# Target: 98.25% overall accuracy (early-stop at 61 epochs)
# =============================================================

import tensorflow as tf
from tensorflow.keras.applications import ResNet50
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

def build_resnet50_model(input_shape: tuple = INPUT_SHAPE,
                         num_classes: int = NUM_CLASSES,
                         dropout_rate: float = DROPOUT_RATE,
                         learning_rate: float = LEARNING_RATE,
                         l2_reg: float = L2_REG,
                         label_smoothing: float = LABEL_SMOOTHING) -> Model:
    """
    Build ResNet50 transfer learning model with frozen ImageNet weights.

    Architecture (paper Section III-B):
      • ResNet50 base — skip connections / bottleneck residual blocks
        (7×7 initial conv → max-pool → 4 residual stages)
        — weights frozen during Phase 1
      • GlobalAveragePooling2D
      • Dense(256, relu) + Dropout(0.3)
      • Dense(4, softmax)

    Adam (lr=1e-4), categorical_crossentropy + label smoothing 0.1.

    Parameters
    ----------
    input_shape    : (H, W, C), default (224, 224, 3)
    num_classes    : 4
    dropout_rate   : 0.30
    learning_rate  : 1e-4
    l2_reg         : 1e-4
    label_smoothing: 0.10

    Returns
    -------
    Compiled Keras Model ready for Phase-1 training.
    """
    inputs = Input(shape=input_shape)
    base   = ResNet50(weights='imagenet', include_top=False,
                      input_tensor=inputs)
    base.trainable = False   # freeze all base layers in Phase 1

    x = base.output
    x = GlobalAveragePooling2D(name='gap')(x)
    x = Dense(256, activation='relu',
               kernel_regularizer=regularizers.l2(l2_reg),
               name='fc_256')(x)
    x = Dropout(dropout_rate, name='dropout')(x)
    outputs = Dense(num_classes, activation='softmax', name='predictions')(x)

    model = Model(inputs=inputs, outputs=outputs, name='ResNet50_BrainTumor')

    model.compile(
        optimizer = Adam(learning_rate=learning_rate),
        loss      = tf.keras.losses.CategoricalCrossentropy(
                        label_smoothing=label_smoothing),
        metrics   = ['accuracy'],
    )
    return model


# ─────────────────────────────────────────────
# PHASE 2: Unfreeze top residual block — fine-tuning
# ─────────────────────────────────────────────

def get_resnet50_fine_tune_model(model: Model,
                                  unfreeze_from_layer: str = 'conv5_block1_1_conv',
                                  fine_tune_lr: float = FINE_TUNE_LR,
                                  label_smoothing: float = LABEL_SMOOTHING) -> Model:
    """
    Unfreeze ResNet50's last residual stage (conv5_block*) and recompile
    with a lower learning rate for Phase-2 fine-tuning.

    BatchNormalization layers are kept frozen to preserve running statistics.

    Parameters
    ----------
    model               : Phase-1 trained model
    unfreeze_from_layer : first layer of conv5 stage
    fine_tune_lr        : 1e-5

    Returns
    -------
    Recompiled model for Phase-2 fine-tuning.
    """
    base_model = model.get_layer('resnet50')
    base_model.trainable = True

    trainable = False
    for layer in base_model.layers:
        if layer.name == unfreeze_from_layer:
            trainable = True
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
    print(f"  ✅ ResNet50 fine-tune: layers from '{unfreeze_from_layer}' unfrozen, "
          f"lr={fine_tune_lr}")
    return model
