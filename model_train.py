"""
╔══════════════════════════════════════════════════════════════╗
║   PneumoAI — Full Training Pipeline                         ║
║   Dataset : Kaggle Chest X-Ray (Pneumonia)                  ║
║   Model   : DenseNet-121 + Custom Head                      ║
║   Output  : models/pneumonia_model_best.h5                  ║
╚══════════════════════════════════════════════════════════════╝

SETUP (run once in VS Code terminal):
  pip install tensorflow==2.15.0 opencv-python scikit-learn matplotlib seaborn

DATASET:
  1. Download from https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
  2. Extract so the folder looks like:
       data/
         chest_xray/
           train/
             NORMAL/      (1341 images)
             PNEUMONIA/   (3875 images)
           val/
             NORMAL/      (8 images)
             PNEUMONIA/   (8 images)
           test/
             NORMAL/      (234 images)
             PNEUMONIA/   (390 images)

USAGE:
  python model_train.py
"""

import os
import sys
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe on Windows
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# ── tensorflow ────────────────────────────────────────────────────────────────
try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress info/warnings
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks, regularizers, optimizers
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.applications import DenseNet121
    from sklearn.metrics import (classification_report, confusion_matrix,
                                 roc_auc_score, roc_curve)
    import seaborn as sns
    print(f"✅  TensorFlow {tf.__version__} loaded")
    HAS_TF = True
except ImportError as e:
    HAS_TF = False
    print(f"❌  Missing dependency: {e}")
    print("    Run: pip install tensorflow scikit-learn matplotlib seaborn")
    sys.exit(1)

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG  — change DATA_DIR if your dataset lives somewhere else
# ══════════════════════════════════════════════════════════════════════════════
IMG_SIZE      = 224
BATCH_SIZE    = 32
EPOCHS        = 30          # EarlyStopping will stop before this if needed
LR_INITIAL    = 1e-4
LR_FINE_TUNE  = 1e-5
DATA_DIR      = Path("data/chest_xray")   # ← point this at your dataset
MODEL_DIR     = Path("models")
LOGS_DIR      = Path("logs")

MODEL_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

BEST_MODEL_PATH  = MODEL_DIR / "pneumonia_model_best.h5"
FINAL_MODEL_PATH = MODEL_DIR / "pneumonia_model_final.h5"
HISTORY_PATH     = MODEL_DIR / "training_history.json"

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 0 — Validate dataset directory
# ══════════════════════════════════════════════════════════════════════════════
def validate_dataset():
    required = [
        DATA_DIR / "train" / "NORMAL",
        DATA_DIR / "train" / "PNEUMONIA",
        DATA_DIR / "val"   / "NORMAL",
        DATA_DIR / "val"   / "PNEUMONIA",
        DATA_DIR / "test"  / "NORMAL",
        DATA_DIR / "test"  / "PNEUMONIA",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print("\n❌  Dataset folders not found:")
        for m in missing:
            print(f"    {m}")
        print(f"\n👉  Download from: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia")
        print(f"    Extract so the root folder is: {DATA_DIR.resolve()}\n")
        sys.exit(1)

    counts = {}
    for split in ("train", "val", "test"):
        for cls in ("NORMAL", "PNEUMONIA"):
            path = DATA_DIR / split / cls
            n = len(list(path.glob("*.jpeg")) + list(path.glob("*.jpg")) + list(path.glob("*.png")))
            counts[f"{split}/{cls}"] = n

    print("\n📊  Dataset summary:")
    print(f"    train/NORMAL    : {counts['train/NORMAL']:>5} images")
    print(f"    train/PNEUMONIA : {counts['train/PNEUMONIA']:>5} images")
    print(f"    val/NORMAL      : {counts['val/NORMAL']:>5} images")
    print(f"    val/PNEUMONIA   : {counts['val/PNEUMONIA']:>5} images")
    print(f"    test/NORMAL     : {counts['test/NORMAL']:>5} images")
    print(f"    test/PNEUMONIA  : {counts['test/PNEUMONIA']:>5} images\n")
    return counts

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — Data generators with augmentation
# ══════════════════════════════════════════════════════════════════════════════
def build_generators():
    print("🔧  Building data generators …")

    # Aggressive augmentation for training (helps with imbalanced data)
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=12,
        width_shift_range=0.10,
        height_shift_range=0.10,
        shear_range=0.08,
        zoom_range=0.10,
        horizontal_flip=True,
        fill_mode="nearest",
        brightness_range=[0.85, 1.15],
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    common = dict(
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb",
        class_mode="binary",
        batch_size=BATCH_SIZE,
    )

    train_gen = train_datagen.flow_from_directory(DATA_DIR / "train", shuffle=True,  **common)
    val_gen   = val_datagen  .flow_from_directory(DATA_DIR / "val",   shuffle=False, **common)
    test_gen  = val_datagen  .flow_from_directory(DATA_DIR / "test",  shuffle=False, **common)

    # class_indices: {"NORMAL": 0, "PNEUMONIA": 1}
    print(f"    Class indices : {train_gen.class_indices}")
    return train_gen, val_gen, test_gen

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — Model: DenseNet-121 + custom classification head
# ══════════════════════════════════════════════════════════════════════════════
def build_model():
    print("🧠  Building model (DenseNet-121 + custom head) …")

    base = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )

    # Freeze all base layers initially (Phase 1)
    base.trainable = False

    inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="xray_input")
    x   = base(inp, training=False)
    x   = layers.GlobalAveragePooling2D(name="gap")(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dense(512, activation="relu",
                        kernel_regularizer=regularizers.l2(1e-4),
                        name="dense_512")(x)
    x   = layers.Dropout(0.50)(x)
    x   = layers.Dense(256, activation="relu",
                        kernel_regularizer=regularizers.l2(1e-4),
                        name="dense_256")(x)
    x   = layers.Dropout(0.30)(x)
    out = layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = models.Model(inp, out, name="PneumoNet")

    model.compile(
        optimizer=optimizers.Adam(LR_INITIAL),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    trainable = sum(np.prod(v.shape) for v in model.trainable_weights)
    total     = sum(np.prod(v.shape) for v in model.weights)
    print(f"    Trainable params : {trainable:,}")
    print(f"    Total params     : {total:,}\n")
    return model, base

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — Class-weight computation
# ══════════════════════════════════════════════════════════════════════════════
def compute_class_weights(train_gen):
    total    = train_gen.n
    n_normal = int(np.sum(train_gen.classes == 0))
    n_pneumo = int(np.sum(train_gen.classes == 1))
    w = {
        0: total / (2.0 * n_normal),   # NORMAL
        1: total / (2.0 * n_pneumo),   # PNEUMONIA
    }
    print(f"⚖️   Class weights → NORMAL: {w[0]:.3f}  PNEUMONIA: {w[1]:.3f}")
    return w

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — Callbacks
# ══════════════════════════════════════════════════════════════════════════════
def make_callbacks(phase: int):
    return [
        callbacks.ModelCheckpoint(
            str(BEST_MODEL_PATH),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_auc",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-8,
            verbose=1,
        ),
        callbacks.TensorBoard(
            log_dir=str(LOGS_DIR / f"phase{phase}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
            histogram_freq=0,
        ),
    ]

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — Training  (2-phase: frozen base → partial fine-tune)
# ══════════════════════════════════════════════════════════════════════════════
def train():
    counts = validate_dataset()
    train_gen, val_gen, test_gen = build_generators()
    model, base = build_model()
    class_weights = compute_class_weights(train_gen)

    # ── Phase 1: train only the new head ────────────────────────────────
    print("=" * 60)
    print("  PHASE 1 — Training classification head (base frozen)")
    print("=" * 60)
    h1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=15,
        callbacks=make_callbacks(1),
        class_weight=class_weights,
        verbose=1,
    )

    # ── Phase 2: unfreeze top-40 DenseNet layers for fine-tuning ────────
    print("\n" + "=" * 60)
    print("  PHASE 2 — Fine-tuning top-40 DenseNet layers")
    print("=" * 60)
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(LR_FINE_TUNE),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    h2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=make_callbacks(2),
        class_weight=class_weights,
        verbose=1,
    )

    # ── Merge histories ──────────────────────────────────────────────────
    full_history = {}
    for key in h1.history:
        full_history[key] = h1.history[key] + h2.history.get(key, [])

    with open(HISTORY_PATH, "w") as f:
    json.dump(
        {k: [float(x) for x in v] for k, v in full_history.items()},
        f, indent=2
    )
    print(f"\n💾  Training history saved → {HISTORY_PATH}")

    # ── Evaluate on test set ─────────────────────────────────────────────
    evaluate(model, test_gen, full_history)

    # ── Save final model ─────────────────────────────────────────────────
    model.save(str(FINAL_MODEL_PATH))
    print(f"💾  Final model saved → {FINAL_MODEL_PATH}")
    print(f"💾  Best model saved  → {BEST_MODEL_PATH}")
    print("\n✅  Training complete!  Run the API with: uvicorn main:app --reload --port 8000\n")

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 6 — Evaluation
# ══════════════════════════════════════════════════════════════════════════════
def evaluate(model, test_gen, history):
    print("\n" + "=" * 60)
    print("  TEST EVALUATION")
    print("=" * 60)

    test_gen.reset()
    results = model.evaluate(test_gen, verbose=0)
    metric_names = ["loss", "accuracy", "auc", "precision", "recall"]
    for name, val in zip(metric_names, results):
        print(f"    {name:<12}: {val:.4f}")

    # Predictions
    test_gen.reset()
    y_prob = model.predict(test_gen, verbose=0).flatten()
    y_pred = (y_prob > 0.5).astype(int)
    y_true = test_gen.classes

    print("\n📋  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["NORMAL", "PNEUMONIA"]))

    auc = roc_auc_score(y_true, y_prob)
    print(f"    ROC-AUC: {auc:.4f}")

    # ── Save plots ───────────────────────────────────────────────────────
    plot_training_curves(history)
    plot_confusion_matrix(y_true, y_pred)
    plot_roc_curve(y_true, y_prob)
    print(f"\n📊  Plots saved in: {MODEL_DIR}/")

def plot_training_curves(history):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("PneumoAI Training Curves", fontsize=14, fontweight="bold")

    for ax, metric, title in zip(
        axes,
        ["accuracy", "loss", "auc"],
        ["Accuracy", "Loss", "AUC"],
    ):
        ax.plot(history[metric],           label="Train", linewidth=2)
        ax.plot(history[f"val_{metric}"],  label="Val",   linewidth=2)
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / "training_curves.png"), dpi=150)
    plt.close()

def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["NORMAL", "PNEUMONIA"],
                yticklabels=["NORMAL", "PNEUMONIA"], ax=ax)
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / "confusion_matrix.png"), dpi=150)
    plt.close()

def plot_roc_curve(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve"); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / "roc_curve.png"), dpi=150)
    plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  GRAD-CAM utility (used by main.py at inference time)
# ══════════════════════════════════════════════════════════════════════════════
def compute_gradcam(model, img_array: np.ndarray,
                    last_conv_layer: str = "conv5_block16_concat") -> np.ndarray:
    """
    Returns a (H, W) heatmap in [0, 1].
    img_array: shape (1, 224, 224, 3), float32, pre-normalised.
    """
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer).output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        loss = preds[:, 0]

    grads      = tape.gradient(loss, conv_out)           # (1, H, W, C)
    pooled     = tf.reduce_mean(grads, axis=(0, 1, 2))   # (C,)
    heatmap    = conv_out[0] @ pooled[..., tf.newaxis]   # (H, W, 1)
    heatmap    = tf.squeeze(heatmap)
    heatmap    = tf.maximum(heatmap, 0)
    heatmap    = heatmap / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()                                # (H, W)


if __name__ == "__main__":
    train()
