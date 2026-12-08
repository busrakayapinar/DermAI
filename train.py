"""Transfer Learning training pipeline for multi-class skin disease classification.

Supports:
- Real DermNet / Kaggle Skin Diseases datasets (--data_dir)
- Built-in synthetic dermatology dataset fallback when --data_dir is omitted
- MobileNetV2 or EfficientNetB0 transfer learning backbones
- Keras Data Augmentation (rotation, zoom, brightness, horizontal flip)
- OpenCV preprocessing alignment (BlackHat + Inpaint, Gaussian Blur, LAB CLAHE)
- Evaluation metrics: Accuracy, Precision, Recall, F1-Score
- Saved artifacts: Confusion Matrix, Loss-Accuracy plots, metrics JSON,
  trained model in ./models/ and copied to Desktop.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from disease_info import CLASS_NAMES, DISEASE_CLASSES
from preprocessing import preprocess_image
from sample_generator import ensure_sample_presets, generate_synthetic_dataset

IMG_SIZE = (224, 224)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_desktop_path() -> Path:
    """Resolve user's Windows OneDrive Desktop or standard Desktop."""
    candidates = [
        Path.home() / "OneDrive" / "Desktop",
        Path.home() / "Desktop",
    ]
    for path in candidates:
        if path.exists():
            return path
    return Path.home() / "Desktop"


def load_preprocessed_dataset(
    data_dir: Path,
    apply_opencv_prep: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load train/val images from DermNet-style folders and apply preprocessing."""
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    def _read_split(split_root: Path) -> tuple[list[np.ndarray], list[int]]:
        images: list[np.ndarray] = []
        labels: list[int] = []
        for idx, class_key in enumerate(CLASS_NAMES):
            class_folder = split_root / class_key
            if not class_folder.exists():
                continue
            for img_path in sorted(class_folder.iterdir()):
                if img_path.suffix.lower() not in VALID_EXTS:
                    continue
                if apply_opencv_prep:
                    prepped = preprocess_image(img_path, target_size=IMG_SIZE)
                    arr = prepped["preprocessed_rgb"].astype(np.float32)
                else:
                    raw = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
                    arr = tf.keras.utils.img_to_array(raw).astype(np.float32)
                images.append(arr)
                labels.append(idx)
        return images, labels

    if train_dir.exists() and val_dir.exists():
        x_tr, y_tr = _read_split(train_dir)
        x_va, y_va = _read_split(val_dir)
    else:
        # Single folder containing class subdirectories -> 80/20 stratified split
        x_all, y_all = _read_split(data_dir)
        if not x_all:
            raise FileNotFoundError(f"No valid class images found in {data_dir}")
        x_tr, x_va, y_tr, y_va = train_test_split(
            x_all,
            y_all,
            test_size=0.2,
            random_state=42,
            stratify=y_all,
        )

    return (
        np.asarray(x_tr, dtype=np.float32),
        np.asarray(y_tr, dtype=np.int32),
        np.asarray(x_va, dtype=np.float32),
        np.asarray(y_va, dtype=np.int32),
    )


def build_augmentation_pipeline() -> tf.keras.Sequential:
    """Keras Data Augmentation pipeline (rotation, zoom, brightness, flip)."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomBrightness(factor=0.18),
        ],
        name="data_augmentation",
    )


def build_transfer_model(
    backbone_name: str = "mobilenetv2",
    num_classes: int = len(CLASS_NAMES),
    trainable_backbone_layers: int = 25,
) -> tf.keras.Model:
    """Build Transfer Learning CNN with MobileNetV2 or EfficientNetB0."""
    inputs = tf.keras.Input(shape=(224, 224, 3), name="skin_image_input")

    if backbone_name.lower() == "efficientnetb0":
        # EfficientNetB0 includes built-in rescaling expecting [0, 255] inputs
        x = inputs
        try:
            base_model = tf.keras.applications.EfficientNetB0(
                include_top=False,
                weights="imagenet",
                input_shape=(224, 224, 3),
            )
        except Exception:
            base_model = tf.keras.applications.EfficientNetB0(
                include_top=False,
                weights=None,
                input_shape=(224, 224, 3),
            )
    else:
        # MobileNetV2 expects [-1, 1] range
        x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(inputs)
        try:
            base_model = tf.keras.applications.MobileNetV2(
                include_top=False,
                weights="imagenet",
                input_shape=(224, 224, 3),
            )
        except Exception:
            base_model = tf.keras.applications.MobileNetV2(
                include_top=False,
                weights=None,
                input_shape=(224, 224, 3),
            )

    # Fine-tune top layers while keeping early generic filters frozen
    base_model.trainable = True
    if trainable_backbone_layers > 0:
        for layer in base_model.layers[:-trainable_backbone_layers]:
            layer.trainable = False
    else:
        base_model.trainable = False

    features = base_model(x, training=False)
    pooled = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(features)
    dropped = tf.keras.layers.Dropout(0.3, name="head_dropout")(pooled)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(dropped)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"skin_ai_{backbone_name.lower()}")
    return model


def save_training_plots(
    history: tf.keras.callbacks.History,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
) -> None:
    """Save Loss-Accuracy curves and Confusion Matrix PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Loss & Accuracy curves
    hist = history.history
    epochs_range = range(1, len(hist["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(epochs_range, hist["accuracy"], label="Eğitim (Train) Accuracy", marker="o")
    axes[0].plot(epochs_range, hist["val_accuracy"], label="Doğrulama (Val) Accuracy", marker="s")
    axes[0].set_title("Model Doğruluk (Accuracy) Grafiği")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_range, hist["loss"], label="Eğitim (Train) Loss", marker="o")
    axes[1].plot(epochs_range, hist["val_loss"], label="Doğrulama (Val) Loss", marker="s")
    axes[1].set_title("Model Kayıp (Loss) Grafiği")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "training_history.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    short_labels = [DISEASE_CLASSES[k]["name_tr"] for k in CLASS_NAMES]

    fig_cm, ax_cm = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        ax=ax_cm,
    )
    ax_cm.set_title("Cilt Hastalıkları Karışıklık Matrisi (Confusion Matrix)")
    ax_cm.set_xlabel("Tahmin Edilen Sınıf")
    ax_cm.set_ylabel("Gerçek Sınıf")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig_cm)


def train(args: argparse.Namespace) -> Path:
    """Run complete training, evaluation, plotting, and Desktop export."""
    tf.keras.utils.set_random_seed(42)

    ensure_sample_presets("samples")

    if args.data_dir and Path(args.data_dir).exists():
        data_dir = Path(args.data_dir)
        print(f"Using dataset directory: {data_dir}")
    else:
        print("No external DermNet dataset provided; generating synthetic dataset...")
        data_dir = generate_synthetic_dataset(
            output_dir="data/synthetic_dermnet",
            train_per_class=args.synthetic_train_per_class,
            val_per_class=args.synthetic_val_per_class,
        )

    x_train, y_train, x_val, y_val = load_preprocessed_dataset(data_dir, apply_opencv_prep=True)
    print(f"Loaded dataset: train={x_train.shape}, val={x_val.shape}")

    augmenter = build_augmentation_pipeline()

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=max(len(x_train), 64), seed=42)
        .batch(args.batch_size)
        .map(lambda imgs, lbls: (augmenter(imgs, training=True), lbls), num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_transfer_model(
        backbone_name=args.backbone,
        num_classes=len(CLASS_NAMES),
        trainable_backbone_layers=20,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluation metrics
    val_probs = model.predict(val_ds, verbose=0)
    y_pred = np.argmax(val_probs, axis=1)

    acc = float(accuracy_score(y_val, y_pred))
    prec = float(precision_score(y_val, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_val, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_val, y_pred, average="weighted", zero_division=0))

    print("\n=== Değerlendirme Metrikleri ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")

    target_names = [DISEASE_CLASSES[k]["name_tr"] for k in CLASS_NAMES]
    cls_report = classification_report(
        y_val,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    output_dir = Path("outputs")
    save_training_plots(history, y_val, y_pred, output_dir)

    metrics_payload = {
        "backbone": args.backbone,
        "epochs_ran": len(history.history["loss"]),
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "f1_score_weighted": round(f1, 4),
        "classification_report": cls_report,
        "class_names": CLASS_NAMES,
    }
    (output_dir / "metrics_report.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Save model in workspace ./models/ and copy to Desktop
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "skin_disease_model.keras"
    model.save(model_path)
    print(f"Model saved to workspace: {model_path.resolve()}")

    if not args.skip_desktop_copy:
        desktop_dir = get_desktop_path()
        desktop_dir.mkdir(parents=True, exist_ok=True)
        desktop_model_path = desktop_dir / "skin_disease_model.keras"
        shutil.copy2(model_path, desktop_model_path)
        print(f"Model copied to Desktop: {desktop_model_path}")

    return model_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train skin disease classification model")
    parser.add_argument("--data_dir", type=str, default="", help="Path to DermNet/Kaggle dataset folder")
    parser.add_argument(
        "--backbone",
        type=str,
        default="mobilenetv2",
        choices=["mobilenetv2", "efficientnetb0"],
        help="Transfer learning backbone architecture",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial Adam learning rate")
    parser.add_argument("--synthetic_train_per_class", type=int, default=40)
    parser.add_argument("--synthetic_val_per_class", type=int, default=12)
    parser.add_argument("--skip_desktop_copy", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    train(parse_args())
