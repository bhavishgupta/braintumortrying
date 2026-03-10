# =============================================================
# 🧠 EfficientNet-B0 — TRANSFER LEARNING MODEL
# Paper: "Brain Tumor Classification in MRI: Insights From
#         LIME and Grad-CAM Explainable AI Techniques"
# Target: 95.58% overall accuracy (early-stop at 143 epochs)
# =============================================================

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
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

def build_efficientnetb0_model(input_shape: tuple = INPUT_SHAPE,
                                num_classes: int = NUM_CLASSES,
                                dropout_rate: float = DROPOUT_RATE,
                                learning_rate: float = LEARNING_RATE,
                                l2_reg: float = L2_REG,
                                label_smoothing: float = LABEL_SMOOTHING) -> Model:
    """
    Build EfficientNet-B0 transfer learning model with frozen ImageNet weights.

    Architecture (paper Section III-B):
      • EfficientNet-B0 base  — MBConv blocks with Squeeze-and-Excitation
        attention and Swish activations; compound-scaled baseline
        — weights frozen during Phase 1
      • GlobalAveragePooling2D
      • Dense(256, relu) + Dropout(0.3)
      • Dense(4, softmax)

    NOTE: EfficientNet includes its own internal rescaling, so the
    rescale=1/255 applied by the generator is compatible: Keras
    EfficientNetB0 applies its own preprocessing internally only when
    include_preprocessing=True (default=True in TF ≥2.8).  We set
    include_preprocessing=False here and handle rescaling in the
    ImageDataGenerator (rescale=1/255) to match the paper's explicit
    Min-Max normalisation step.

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
    try:
        # TF ≥ 2.8: disable built-in rescaling so ImageDataGenerator
        # rescale=1/255 is the sole normalisation (matches paper)
        base = EfficientNetB0(weights='imagenet', include_top=False,
                              input_tensor=inputs,
                              include_preprocessing=False)
    except TypeError:
        # Older TF versions lack include_preprocessing parameter
        base = EfficientNetB0(weights='imagenet', include_top=False,
                              input_tensor=inputs)

    base.trainable = False   # freeze all base layers in Phase 1

    x = base.output
    x = GlobalAveragePooling2D(name='gap')(x)
    x = Dense(256, activation='relu',
               kernel_regularizer=regularizers.l2(l2_reg),
               name='fc_256')(x)
    x = Dropout(dropout_rate, name='dropout')(x)
    outputs = Dense(num_classes, activation='softmax', name='predictions')(x)

    model = Model(inputs=inputs, outputs=outputs,
                  name='EfficientNetB0_BrainTumor')

    model.compile(
        optimizer = Adam(learning_rate=learning_rate),
        loss      = tf.keras.losses.CategoricalCrossentropy(
                        label_smoothing=label_smoothing),
        metrics   = ['accuracy'],
    )
    return model


# ─────────────────────────────────────────────
# PHASE 2: Unfreeze top MBConv blocks — fine-tuning
# ─────────────────────────────────────────────

def get_efficientnetb0_fine_tune_model(
        model: Model,
        unfreeze_from_layer: str = 'block6a_expand_conv',
        fine_tune_lr: float = FINE_TUNE_LR,
        label_smoothing: float = LABEL_SMOOTHING) -> Model:
    """
    Unfreeze the last two MBConv stages of EfficientNet-B0 and recompile
    with a lower learning rate for Phase-2 fine-tuning.

    BatchNormalization layers are kept frozen to preserve running statistics.

    Parameters
    ----------
    model               : Phase-1 trained model
    unfreeze_from_layer : first layer of block6 (second-to-last MBConv stage)
    fine_tune_lr        : 1e-5

    Returns
    -------
    Recompiled model for Phase-2 fine-tuning.
    """
    base_model = model.get_layer('efficientnetb0')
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
    print(f"  ✅ EfficientNetB0 fine-tune: layers from '{unfreeze_from_layer}' "
          f"unfrozen, lr={fine_tune_lr}")
    return model
