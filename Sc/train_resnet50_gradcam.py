"""
================================================================================
KODE PROGRAM PENELITIAN SKRIPSI (VERSI v2.0 - 3 PARTISI MURNI: TRAIN-VAL-TEST)
Judul   : Klasifikasi Multi-Kelas Tumor Otak Citra MRI Menggunakan ResNet50
          dengan Interpretasi Grad-CAM
Peneliti: Aw. Avril Rindra Pratama (2311102441032)
Prodi   : S1 Teknik Informatika - Universitas Muhammadiyah Kalimantan Timur
Pembimbing: Abdul Rahim, S.Kom., M.Kom.
Repo    : https://github.com/AwAvrilRindraPratama/DataSetMRI.git

SKEMA PARTISI PER LIPATAN (STRATIFIED 5-FOLD CV - 3 PARTISI MURNI):
- Total Dataset Terkurasi : 1.600 citra MRI unik (0% duplikasi MD5; 400/kelas)
  * Struktur Fisik Repo   : Training (1.024 / 64%) | Validation (256 / 16%) | Testing (320 / 20%)
- Tiap Fold (k = 1..5)    :
  * Test Murni (20%)      : 320 citra (80/kelas)  -> DIKUNCI 100% selama model.fit()
  * Train Pool (80%)      : 1.280 citra -> dipecah terstratifikasi 80:20:
      - Train Aktif (64%) : 1.024 citra (256/kelas) -> Augmentasi geometris ringan
      - Validasi (16%)    : 256 citra (64/kelas)    -> Tanpa augmentasi, dipantau
                            EarlyStopping & ReduceLROnPlateau
================================================================================
"""

import os
import csv
import json
import time
import shutil
import random
import hashlib
import argparse
import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
    auc,
)

# ==============================================================================
# 1. KONFIGURASI PARAMETER & PENGUNCI KEACAKAN (TABEL II.4 PROPOSAL)
# ==============================================================================
SEED = 42


def set_global_seed(seed=SEED):
    """Mengunci seluruh generator angka acak agar eksperimen 100% dapat direproduksi."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


set_global_seed(SEED)

# Deteksi otomatis lokasi folder dataset (mendukung lokal, GitHub repo, Colab, & Kaggle)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATASET_CANDIDATES = [
    os.path.join(_SCRIPT_DIR, "dataset_1600"),
    os.path.abspath(os.path.join(_SCRIPT_DIR, "..")),
    r"D:\Metopen\dataset_1600",
    "/content/DataSetMRI",
    "/content/dataset_1600",
    "/kaggle/working/DataSetMRI",
    "/kaggle/input/dataset-mri-tumor-otak-1600-umkt",
]


def _auto_find_dataset_dir():
    for p in _DEFAULT_DATASET_CANDIDATES:
        if os.path.isdir(os.path.join(p, "Training")) and os.path.isdir(
            os.path.join(p, "Testing")
        ):
            return p
    if os.path.isdir("/kaggle/input"):
        for root, dirs, _ in os.walk("/kaggle/input"):
            if "Training" in dirs and "Testing" in dirs:
                return root
    return r"D:\Metopen\dataset_1600"


DATASET_DIR = _auto_find_dataset_dir()
OUTPUT_DIR = os.path.join(os.getcwd(), "outputs_5fold_3partisi")

IMG_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
BATCH_SIZE = 32
N_SPLITS = 5
VAL_SPLIT_RATIO = 0.20  # 20% dari 1.280 train pool = 256 citra (16% dari total 1.600)
DROPOUT_RATE = 0.4
LR_FREEZE = 1e-4
LR_FINETUNE = 1e-5
EPOCHS_WARMUP = 15
EPOCHS_FINETUNE = 15
EPOCHS_FULL_FREEZE = 30
TARGET_LAYER = "conv5_block3_out"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = len(CLASSES)
SPLIT_FOLDERS = ["Training", "Validation", "Testing"]


# ==============================================================================
# 2. PENGUMPULAN DATA & VERIFIKASI INTEGRITAS 3 PARTISI (SUBBAB II.3.1)
# ==============================================================================
def collect_dataset(dataset_dir, classes, verify_md5=True):
    """Mengumpulkan 1.600 path citra dari Training, Validation, dan Testing beserta labelnya."""
    filepaths, labels = [], []
    folder_counts = {}

    for split_folder in SPLIT_FOLDERS:
        split_path = os.path.join(dataset_dir, split_folder)
        if not os.path.isdir(split_path):
            continue
        folder_counts[split_folder] = {}
        for class_idx, class_name in enumerate(classes):
            class_path = os.path.join(split_path, class_name)
            if not os.path.isdir(class_path):
                folder_counts[split_folder][class_name] = 0
                continue
            cls_files = [
                fname
                for fname in sorted(os.listdir(class_path))
                if fname.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            folder_counts[split_folder][class_name] = len(cls_files)
            for fname in cls_files:
                filepaths.append(os.path.join(class_path, fname))
                labels.append(class_idx)

    filepaths = np.array(filepaths)
    labels = np.array(labels, dtype=np.int32)

    print(
        "Distribusi Direktori Fisik Dataset (Visualisasi Proporsi 64%:16%:20%):\n"
        "  (Catatan: Pada Stratified 5-Fold CV, seluruh 1.600 citra diputar bergilir 5 kali\n"
        "   dengan tetap mempertahankan proporsi tepat 1.024 Latih : 256 Val : 320 Uji di tiap fold.)"
    )
    for split_folder, cls_map in folder_counts.items():
        tot = sum(cls_map.values())
        detail = ", ".join(f"{c}={cls_map[c]}" for c in classes)
        print(f"  - {split_folder:10s}: {tot:4d} citra ({detail})")

    if verify_md5 and len(filepaths) > 0:
        hashes = set()
        for fp in filepaths:
            with open(fp, "rb") as f:
                hashes.add(hashlib.md5(f.read()).hexdigest())
        dup_count = len(filepaths) - len(hashes)
        print(
            f"Verifikasi Integritas MD5: {len(hashes)}/{len(filepaths)} unik "
            f"(Duplikat biner: {dup_count})"
        )
        assert dup_count == 0, f"Terdeteksi {dup_count} citra duplikat MD5!"

    return filepaths, labels


# ==============================================================================
# 3. PERSIAPAN DATA & AUGMENTASI GEOMETRIS RINGAN (SUBBAB II.3.2)
# ==============================================================================
# Rotasi +-10 derajat setara dengan factor = 10 / 360 = 0.0278 (~0.028)
mild_augmentation = models.Sequential(
    [
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(factor=0.028, fill_mode="nearest", seed=SEED),
    ],
    name="mild_geometric_augmentation",
)
# Inisialisasi state variabel augmentasi di luar tf.data.Dataset.map (kompatibel Keras 3)
_ = mild_augmentation(tf.zeros((1, 224, 224, 3)), training=False)


def parse_and_preprocess(filepath, label, training=False):
    """Membaca berkas JPEG, resize bilinear 224x224, augmentasi latih (2A), & normalisasi ImageNet."""
    img_bytes = tf.io.read_file(filepath)
    img = tf.image.decode_jpeg(img_bytes, channels=3)
    img = tf.image.resize(img, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)

    if training:
        img = mild_augmentation(tf.expand_dims(img, axis=0), training=True)[0]

    img = preprocess_input(img)
    label_onehot = tf.one_hot(label, depth=NUM_CLASSES)
    return img, label_onehot


def build_tf_dataset(paths, labels, training=False):
    """Membangun tf.data.Dataset (training=True hanya untuk Data Latih 1.024 citra)."""
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(
            buffer_size=len(paths), seed=SEED, reshuffle_each_iteration=True
        )
    ds = ds.map(
        lambda p, y: parse_and_preprocess(p, y, training=training),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ==============================================================================
# 4. PERANCANGAN MODEL RESNET50 & PARTIAL FINE-TUNING (SUBBAB II.3.3 & KODE II.1)
# ==============================================================================
def resolve_imagenet_weights(dataset_dir=DATASET_DIR):
    """Mendeteksi bobot ImageNet lokal (untuk lingkungan offline) atau mengunduh otomatis."""
    w_name = "resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5"
    candidates = [
        os.path.join(dataset_dir, "Sc", w_name),
        os.path.join(dataset_dir, w_name),
        os.path.join(_SCRIPT_DIR, w_name),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    if os.path.isdir("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            if w_name in files:
                return os.path.join(root, w_name)
    return "imagenet"


def build_resnet50_classifier(dataset_dir=DATASET_DIR):
    """Membangun model fungsional ResNet50 (Full-Freeze / Fase 1 Warm-up)."""
    weights_src = resolve_imagenet_weights(dataset_dir)
    base_model = ResNet50(
        weights=weights_src, include_top=False, input_shape=INPUT_SHAPE
    )
    for layer in base_model.layers:
        layer.trainable = False

    x = layers.GlobalAveragePooling2D(name="gap")(base_model.output)
    x = layers.Dropout(DROPOUT_RATE, seed=SEED, name="dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = models.Model(
        inputs=base_model.input, outputs=outputs, name="ResNet50_BrainTumor_4Class"
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LR_FREEZE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def unfreeze_conv5_block3(model):
    """Membuka pembekuan blok 'conv5_block3' (BatchNorm tetap beku) untuk Partial Fine-Tuning."""
    for layer in model.layers:
        if layer.name.startswith("conv5_block3"):
            layer.trainable = not isinstance(layer, layers.BatchNormalization)
        elif layer.name in ["gap", "dropout", "predictions"]:
            layer.trainable = True
        else:
            layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LR_FINETUNE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_callbacks():
    """Membuat instance baru EarlyStopping & ReduceLROnPlateau khusus memantau Validation Set (256 citra)."""
    return [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, min_lr=1e-6),
    ]


# ==============================================================================
# 5. EKSTRAKSI VISUALISASI GRAD-CAM (SUBBAB II.3.4 - PERSAMAAN 1 & 2)
# ==============================================================================
def build_grad_model(model, target_layer=TARGET_LAYER):
    """Membangun sub-model ekstraktor fitur konvolusi akhir & output prediksi sekali per fold."""
    conv_layer = model.get_layer(target_layer)
    return models.Model(inputs=model.input, outputs=[conv_layer.output, model.output])


def extract_gradcam(
    img_preprocessed, model, target_layer=TARGET_LAYER, class_idx=None, grad_model=None
):
    """Mengekstrak peta aktivasi Grad-CAM dari layer 'conv5_block3_out'."""
    if grad_model is None:
        grad_model = build_grad_model(model, target_layer=target_layer)

    inp_tensor = tf.cast(img_preprocessed, tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(inp_tensor, training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        if class_idx is None:
            class_idx = int(tf.argmax(predictions[0]))
        target_score = predictions[:, class_idx]

    # Persamaan (1): Bobot kepentingan kanal alpha_k^c
    grads = tape.gradient(target_score, conv_outputs)
    alpha_kc = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Persamaan (2): Kombinasi linear berbobot + ReLU
    feature_maps = conv_outputs[0]
    cam = tf.reduce_sum(tf.multiply(feature_maps, alpha_kc), axis=-1)
    cam = tf.maximum(cam, 0.0)

    cam_np = cam.numpy()
    cam_max = np.max(cam_np)
    if cam_max > 0:
        cam_np = cam_np / cam_max
    heatmap_224 = cv2.resize(cam_np, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
    prob_score = float(predictions[0, class_idx].numpy())

    return heatmap_224, class_idx, prob_score


def create_gradcam_overlay(rgb_img_224, heatmap_224, alpha=0.4):
    """Menumpangkan peta panas warna JET di atas citra MRI asli."""
    heatmap_uint8 = np.uint8(255 * heatmap_224)
    heatmap_jet_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_jet_rgb = cv2.cvtColor(heatmap_jet_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(
        rgb_img_224.astype(np.uint8), 1.0 - alpha, heatmap_jet_rgb, alpha, 0
    )
    return overlay


# ==============================================================================
# 6. PENGUJIAN KUANTITATIF FAITHFULNESS XAI (SUBBAB II.3.5 - PERSAMAAN 9 & 10)
# ==============================================================================
def compute_xai_faithfulness_metrics(model, test_paths, target_layer=TARGET_LAYER):
    """Menghitung Average Drop (%) dan Increase in Confidence (%) pada 320 citra uji murni."""
    grad_model = build_grad_model(model, target_layer=target_layer)
    drop_values = []
    confidence_increases = []

    masked_inputs = []
    pred_classes = []
    y_nc_list = []

    for path in test_paths:
        img_bgr = cv2.imread(path)
        img_rgb = cv2.cvtColor(
            cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        img_float = img_rgb.astype(np.float32)

        # Skor keyakinan pada citra asli utuh (Y_n^c)
        inp_full = preprocess_input(np.expand_dims(img_float.copy(), axis=0))
        heatmap_224, pred_class, y_nc = extract_gradcam(
            inp_full, model, target_layer=target_layer, grad_model=grad_model
        )

        # Citra penjelasan termasker: E_n = I_n * L_GradCAM
        explanation_img = img_float * np.expand_dims(heatmap_224, axis=-1)
        inp_masked = preprocess_input(explanation_img.copy())

        masked_inputs.append(inp_masked)
        pred_classes.append(pred_class)
        y_nc_list.append(y_nc)

    # Inferensi batch untuk seluruh citra termasker
    masked_batch = np.array(masked_inputs, dtype=np.float32)
    preds_masked_all = model.predict(masked_batch, batch_size=BATCH_SIZE, verbose=0)

    for idx, (pred_class, y_nc) in enumerate(zip(pred_classes, y_nc_list)):
        o_nc = float(preds_masked_all[idx, pred_class])

        # Persamaan (9): Average Drop (%)
        drop_n = max(0.0, y_nc - o_nc) / max(y_nc, 1e-8)
        drop_values.append(drop_n)

        # Persamaan (10): Increase in Confidence (%)
        confidence_increases.append(1.0 if o_nc > y_nc else 0.0)

    average_drop_pct = float(np.mean(drop_values) * 100.0)
    increase_conf_pct = float(np.mean(confidence_increases) * 100.0)
    return average_drop_pct, increase_conf_pct


# ==============================================================================
# 7. EKSEKUSI LINTAS-LIPATAN 3 PARTISI & VISUALISASI (SUBBAB II.3.5 & II.3.6)
# ==============================================================================
def merge_histories(h1, h2=None):
    """Menggabungkan riwayat pelatihan Fase 1 (Warm-up) dan Fase 2 (Fine-Tuning)."""
    merged = {}
    for k, v in h1.history.items():
        merged[k] = [float(x) for x in v]
    if h2 is not None:
        for k, v in h2.history.items():
            if k in merged:
                merged[k].extend([float(x) for x in v])
            else:
                merged[k] = [float(x) for x in v]
    return merged


def save_fold_visualizations(
    fold_idx,
    scenario,
    test_labels,
    y_preds,
    y_probs,
    model,
    test_paths,
    history_dict,
    output_dir,
):
    """Menyimpan Kurva Pelatihan (Train vs Val Internal), CM, ROC-AUC, dan Panel Grad-CAM."""
    os.makedirs(output_dir, exist_ok=True)

    # 1. Plot Kurva Pelatihan (Train 1.024 vs Validation Internal 256)
    epochs_range = range(1, len(history_dict.get("loss", [])) + 1)
    if len(epochs_range) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
        ax1.plot(
            epochs_range,
            history_dict["accuracy"],
            "b-o",
            markersize=3,
            label="Train Accuracy (1.024)",
        )
        ax1.plot(
            epochs_range,
            history_dict["val_accuracy"],
            "r-s",
            markersize=3,
            label="Val Accuracy (256 Internal)",
        )
        if scenario == "partial_finetune" and len(epochs_range) > EPOCHS_WARMUP:
            ax1.axvline(
                x=EPOCHS_WARMUP,
                color="green",
                linestyle="--",
                label="Mulai Fine-Tuning",
            )
        ax1.set_title(f"Kurva Akurasi - {scenario} (Fold {fold_idx})")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Accuracy")
        ax1.legend(loc="lower right")
        ax1.grid(True, alpha=0.3)

        ax2.plot(
            epochs_range,
            history_dict["loss"],
            "b-o",
            markersize=3,
            label="Train Loss (1.024)",
        )
        ax2.plot(
            epochs_range,
            history_dict["val_loss"],
            "r-s",
            markersize=3,
            label="Val Loss (256 Internal)",
        )
        if scenario == "partial_finetune" and len(epochs_range) > EPOCHS_WARMUP:
            ax2.axvline(
                x=EPOCHS_WARMUP,
                color="green",
                linestyle="--",
                label="Mulai Fine-Tuning",
            )
        ax2.set_title(f"Kurva Loss - {scenario} (Fold {fold_idx})")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Categorical Cross-Entropy Loss")
        ax2.legend(loc="upper right")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"learning_curve_{scenario}_fold{fold_idx}.png"),
            dpi=300,
        )
        plt.close()

    # 2. Plot Confusion Matrix per Fold (pada 320 Data Uji Murni)
    cm = confusion_matrix(test_labels, y_preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(cmap="Blues", ax=ax, values_format="d", colorbar=False)
    ax.set_title(f"Confusion Matrix Test Murni (320) - {scenario} (Fold {fold_idx})")
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"cm_{scenario}_fold{fold_idx}.png"), dpi=300
    )
    plt.close()

    # 3. Plot Kurva ROC One-vs-Rest (pada 320 Data Uji Murni)
    y_onehot = tf.keras.utils.to_categorical(test_labels, num_classes=NUM_CLASSES)
    plt.figure(figsize=(6.5, 5))
    for i, cls_name in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_onehot[:, i], y_probs[:, i])
        cls_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=1.8, label=f"{cls_name} (AUC = {cls_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1.2)
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title(f"Kurva ROC One-vs-Rest - {scenario} (Fold {fold_idx})")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"roc_{scenario}_fold{fold_idx}.png"), dpi=300
    )
    plt.close()

    # 4. Panel Grad-CAM 4 Kelas (sampel dari 320 Data Uji Murni)
    grad_model = build_grad_model(model, target_layer=TARGET_LAYER)
    fig, axes = plt.subplots(4, 3, figsize=(9.5, 11.5))
    for cls_idx, cls_name in enumerate(CLASSES):
        cls_indices = np.where(test_labels == cls_idx)[0]
        sample_path = test_paths[cls_indices[0]]

        img_bgr = cv2.imread(sample_path)
        img_rgb = cv2.cvtColor(
            cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        inp = preprocess_input(
            np.expand_dims(img_rgb.astype(np.float32).copy(), axis=0)
        )
        heatmap, pred_idx, conf = extract_gradcam(inp, model, grad_model=grad_model)
        overlay = create_gradcam_overlay(img_rgb, heatmap, alpha=0.4)

        axes[cls_idx, 0].imshow(img_rgb)
        axes[cls_idx, 0].set_title(f"Citra Asli: {cls_name}")
        axes[cls_idx, 0].axis("off")

        axes[cls_idx, 1].imshow(heatmap, cmap="jet")
        axes[cls_idx, 1].set_title("Peta Aktivasi Grad-CAM")
        axes[cls_idx, 1].axis("off")

        axes[cls_idx, 2].imshow(overlay)
        axes[cls_idx, 2].set_title(f"Pred: {CLASSES[pred_idx]} ({conf*100:.1f}%)")
        axes[cls_idx, 2].axis("off")

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"gradcam_{scenario}_fold{fold_idx}.png"), dpi=300
    )
    plt.close()


def run_experiment(
    scenario="partial_finetune", dataset_dir=DATASET_DIR, output_dir=OUTPUT_DIR
):
    """Menjalankan Stratified 5-Fold CV (3 Partisi Murni: 1.024 Train : 256 Val : 320 Test)."""
    os.makedirs(output_dir, exist_ok=True)
    filepaths, labels = collect_dataset(dataset_dir, CLASSES, verify_md5=True)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_results = []
    total_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for fold_idx, (train_pool_idx, test_idx) in enumerate(
        skf.split(filepaths, labels), start=1
    ):
        t0 = time.time()
        print(
            f"\n==================== FOLD {fold_idx}/{N_SPLITS} [{scenario}] ===================="
        )
        set_global_seed(SEED + fold_idx)

        # 1) Isolasi 1 Fold (320 citra = 20%) sebagai Test Set Murni (DIKUNCI selama training)
        test_paths, test_labels = filepaths[test_idx], labels[test_idx]

        # 2) Pecah 4 Fold Train Pool (1.280 citra) -> 80% Train Aktif (1.024) + 20% Validasi Internal (256)
        train_pool_paths = filepaths[train_pool_idx]
        train_pool_labels = labels[train_pool_idx]
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=VAL_SPLIT_RATIO, random_state=SEED + fold_idx
        )
        inner_tr_rel, inner_val_rel = next(
            sss.split(train_pool_paths, train_pool_labels)
        )
        train_paths = train_pool_paths[inner_tr_rel]
        train_labels = train_pool_labels[inner_tr_rel]
        val_paths = train_pool_paths[inner_val_rel]
        val_labels = train_pool_labels[inner_val_rel]

        # 3) Verifikasi Zero-Leakage antar 3 partisi
        assert len(set(train_paths) & set(val_paths)) == 0, "LEAKAGE: Train & Val!"
        assert len(set(train_paths) & set(test_paths)) == 0, "LEAKAGE: Train & Test!"
        assert len(set(val_paths) & set(test_paths)) == 0, "LEAKAGE: Val & Test!"
        print(
            f"Partisi Fold {fold_idx} (Zero-Leakage Verified): "
            f"Train={len(train_paths)} (64%) | Val={len(val_paths)} (16%) | Test Murni={len(test_paths)} (20%)"
        )

        # 4) Bangun 3 pipeline dataset terpisah
        train_ds = build_tf_dataset(train_paths, train_labels, training=True)
        val_ds = build_tf_dataset(val_paths, val_labels, training=False)
        test_ds = build_tf_dataset(test_paths, test_labels, training=False)

        model = build_resnet50_classifier(dataset_dir)

        # 5) Pelatihan hanya melihat train_ds & val_ds (test_ds TIDAK DISENTUH)
        if scenario == "full_freeze":
            h1 = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=EPOCHS_FULL_FREEZE,
                callbacks=build_callbacks(),
                verbose=2,
            )
            history_dict = merge_histories(h1)
        elif scenario == "partial_finetune":
            h1 = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=EPOCHS_WARMUP,
                callbacks=build_callbacks(),
                verbose=2,
            )
            model = unfreeze_conv5_block3(model)
            h2 = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=EPOCHS_FINETUNE,
                callbacks=build_callbacks(),
                verbose=2,
            )
            history_dict = merge_histories(h1, h2)

        # Evaluasi singkat pada Validation Set internal (256 citra) untuk transparansi audit
        val_loss_final, val_acc_final = model.evaluate(val_ds, verbose=0)

        # 6) Buka Test Set Murni (320 citra) SEKALI untuk Evaluasi Final (Persamaan 3-6)
        y_probs = model.predict(test_ds, verbose=0)
        y_preds = np.argmax(y_probs, axis=1)
        y_onehot = tf.keras.utils.to_categorical(test_labels, num_classes=NUM_CLASSES)

        acc = accuracy_score(test_labels, y_preds) * 100.0
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            test_labels, y_preds, average="macro", zero_division=0
        )
        per_cls_p, per_cls_r, per_cls_f1, _ = precision_recall_fscore_support(
            test_labels,
            y_preds,
            average=None,
            labels=range(NUM_CLASSES),
            zero_division=0,
        )
        macro_auc = roc_auc_score(
            y_onehot, y_probs, multi_class="ovr", average="macro"
        )
        cm = confusion_matrix(test_labels, y_preds)
        total_cm += cm

        # 7) Evaluasi Faithfulness Grad-CAM pada 320 Data Uji Murni (Persamaan 9 & 10)
        avg_drop, inc_conf = compute_xai_faithfulness_metrics(model, test_paths)

        save_fold_visualizations(
            fold_idx,
            scenario,
            test_labels,
            y_preds,
            y_probs,
            model,
            test_paths,
            history_dict,
            output_dir,
        )

        elapsed = time.time() - t0
        print(
            f"[Fold {fold_idx} Selesai dalam {elapsed:.1f}s] "
            f"ValAcc(256): {val_acc_final*100:.2f}% | TestAcc(320): {acc:.2f}% | "
            f"Macro-F1: {macro_f1*100:.2f}% | ROC-AUC: {macro_auc*100:.2f}% | "
            f"AvgDrop: {avg_drop:.2f}% | IncConf: {inc_conf:.2f}%"
        )

        fold_results.append(
            {
                "fold": fold_idx,
                "partition_counts": {
                    "train": int(len(train_paths)),
                    "validation": int(len(val_paths)),
                    "test": int(len(test_paths)),
                    "overlap": 0,
                },
                "val_loss_restored": float(val_loss_final),
                "val_accuracy_restored_pct": float(val_acc_final * 100.0),
                "accuracy_pct": float(acc),
                "macro_precision_pct": float(macro_p * 100.0),
                "macro_recall_pct": float(macro_r * 100.0),
                "macro_f1_pct": float(macro_f1 * 100.0),
                "roc_auc_ovr_pct": float(macro_auc * 100.0),
                "average_drop_pct": float(avg_drop),
                "increase_in_confidence_pct": float(inc_conf),
                "elapsed_seconds": float(elapsed),
                "per_class": {
                    CLASSES[i]: {
                        "precision_pct": float(per_cls_p[i] * 100.0),
                        "recall_pct": float(per_cls_r[i] * 100.0),
                        "f1_pct": float(per_cls_f1[i] * 100.0),
                    }
                    for i in range(NUM_CLASSES)
                },
                "confusion_matrix": cm.tolist(),
                "history": history_dict,
            }
        )

        # Bersihkan sesi graf di akhir setiap lipatan agar memori GPU tidak bocor
        tf.keras.backend.clear_session()

    # Simpan Confusion Matrix Total Gabungan 5-Fold (1.600 citra uji murni kumulatif)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    disp = ConfusionMatrixDisplay(confusion_matrix=total_cm, display_labels=CLASSES)
    disp.plot(cmap="Blues", ax=ax, values_format="d", colorbar=False)
    ax.set_title(
        f"Total Confusion Matrix 5-Fold Test Murni (1.600 Citra) - {scenario}"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"cm_total_5fold_{scenario}.png"), dpi=300)
    plt.close()

    # Ringkasan Rata-rata & Simpangan Baku 5-Fold (Persamaan 7 & 8)
    aggregate = {}
    for metric_name in [
        "val_accuracy_restored_pct",
        "accuracy_pct",
        "macro_precision_pct",
        "macro_recall_pct",
        "macro_f1_pct",
        "roc_auc_ovr_pct",
        "average_drop_pct",
        "increase_in_confidence_pct",
    ]:
        values = [f[metric_name] for f in fold_results]
        aggregate[metric_name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }

    report_path = os.path.join(output_dir, f"hasil_evaluasi_5fold_{scenario}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "v2.0-3partisi",
                "split_scheme": "Stratified 5-Fold CV (Train 1024 [64%] : Val 256 [16%] : Test 320 [20%])",
                "scenario": scenario,
                "folds": fold_results,
                "total_confusion_matrix_5fold": total_cm.tolist(),
                "aggregate_mean_std": aggregate,
            },
            f,
            indent=2,
        )

    return aggregate, fold_results


def export_bab3_tables(
    res_freeze, folds_freeze, res_finetune, folds_finetune, output_dir
):
    """Menghasilkan Tabel Bab III siap pakai dalam format Markdown (.md) dan CSV (.csv)."""
    csv_path = os.path.join(output_dir, "Tabel_Rekapitulasi_Bab3_5Fold_3Partisi.csv")
    md_path = os.path.join(output_dir, "Tabel_Rekapitulasi_Bab3_5Fold_3Partisi.md")

    metric_labels = [
        ("val_accuracy_restored_pct", "Akurasi Validasi Internal 256 (%)"),
        ("accuracy_pct", "Akurasi Uji Murni 320 (%)"),
        ("macro_precision_pct", "Presisi Makro (%)"),
        ("macro_recall_pct", "Recall Makro (%)"),
        ("macro_f1_pct", "Macro F1-Score (%)"),
        ("roc_auc_ovr_pct", "ROC-AUC OvR (%)"),
        ("average_drop_pct", "Average Drop (%) [Rendah = Baik]"),
        ("increase_in_confidence_pct", "Increase in Confidence (%) [Tinggi = Baik]"),
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(
            [
                "Metrik Evaluasi (5-Fold CV - 3 Partisi Murni)",
                "Skenario 1: Full-Freeze (Mean ± Std)",
                "Skenario 2: Partial Fine-Tuning (Mean ± Std)",
                "Selisih (Delta)",
            ]
        )
        for key, label in metric_labels:
            m1, s1 = res_freeze[key]["mean"], res_freeze[key]["std"]
            m2, s2 = res_finetune[key]["mean"], res_finetune[key]["std"]
            delta = m2 - m1
            writer.writerow(
                [label, f"{m1:.2f} ± {s1:.2f}", f"{m2:.2f} ± {s2:.2f}", f"{delta:+.2f}"]
            )

    md_lines = [
        "# Rekapitulasi Hasil Eksperimen Bab III (Stratified 5-Fold CV — 3 Partisi Murni: 1.024 Train : 256 Val : 320 Test)",
        "",
        "## 1. Tabel Perbandingan Utama: Skenario 1 (Full-Freeze) vs. Skenario 2 (Partial Fine-Tuning `conv5_block3`)",
        "",
        "| Metrik Evaluasi (5-Fold CV) | Skenario 1: Full-Freeze ($\\mu \\pm \\sigma$) | Skenario 2: Partial Fine-Tuning ($\\mu \\pm \\sigma$) | Selisih ($\\Delta$) |",
        "|:--|--:|--:|--:|",
    ]
    for key, label in metric_labels:
        m1, s1 = res_freeze[key]["mean"], res_freeze[key]["std"]
        m2, s2 = res_finetune[key]["mean"], res_finetune[key]["std"]
        delta = m2 - m1
        md_lines.append(
            f"| {label} | {m1:.2f} ± {s1:.2f} | {m2:.2f} ± {s2:.2f} | {delta:+.2f} |"
        )

    for title_sc, folds_data in [
        ("2. Rincian Per Lipatan — Skenario 1 (Full-Freeze)", folds_freeze),
        (
            "3. Rincian Per Lipatan — Skenario 2 (Partial Fine-Tuning `conv5_block3`)",
            folds_finetune,
        ),
    ]:
        md_lines.extend(
            [
                "",
                f"## {title_sc}",
                "",
                "| Fold | Val Acc (%) | Test Acc (%) | Presisi (%) | Recall (%) | Macro-F1 (%) | ROC-AUC (%) | Average Drop (%) | Inc. Confidence (%) |",
                "|:--:|--:|--:|--:|--:|--:|--:|--:|--:|",
            ]
        )
        for f in folds_data:
            md_lines.append(
                f"| Fold {f['fold']} | {f['val_accuracy_restored_pct']:.2f} | {f['accuracy_pct']:.2f} | "
                f"{f['macro_precision_pct']:.2f} | {f['macro_recall_pct']:.2f} | {f['macro_f1_pct']:.2f} | "
                f"{f['roc_auc_ovr_pct']:.2f} | {f['average_drop_pct']:.2f} | {f['increase_in_confidence_pct']:.2f} |"
            )

    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write("\n".join(md_lines) + "\n")


def print_comparison_summary(res_freeze, res_finetune):
    """Mencetak tabel komparasi akhir (Mean +- Std) antara kedua skenario."""
    print("\n" + "=" * 90)
    print(
        f"{'METRIK EVALUASI (5-FOLD 3-PARTISI)':38s} | {'FULL-FREEZE':22s} | {'PARTIAL FINE-TUNE':22s}"
    )
    print("-" * 90)
    for k in res_freeze:
        m1, s1 = res_freeze[k]["mean"], res_freeze[k]["std"]
        m2, s2 = res_finetune[k]["mean"], res_finetune[k]["std"]
        print(f"{k:38s} | {m1:8.2f} ± {s1:6.2f}     | {m2:8.2f} ± {s2:6.2f}")
    print("=" * 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Eksperimen 5-Fold CV (3 Partisi: Train-Val-Test) ResNet50 + Grad-CAM MRI Tumor Otak"
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=DATASET_DIR,
        help="Path menuju direktori dataset_1600 / DataSetMRI",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=OUTPUT_DIR,
        help="Path direktori keluaran hasil evaluasi dan plot",
    )
    args = parser.parse_args()

    paths, lbls = collect_dataset(args.dataset_dir, CLASSES, verify_md5=True)
    print(
        f"Dataset siap: {len(paths)} citra ({len(CLASSES)} kelas seimbang) dari {args.dataset_dir}"
    )
    gpus = tf.config.list_physical_devices("GPU")
    print("GPU terdeteksi:", gpus)
    if not gpus:
        print(
            "[PERINGATAN] GPU tidak terdeteksi! Pelatihan di CPU akan jauh lebih lambat. "
            "Aktifkan akselerator GPU T4 di Google Colab / Kaggle."
        )

    hasil_freeze, folds_freeze = run_experiment(
        scenario="full_freeze",
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
    )
    hasil_finetune, folds_finetune = run_experiment(
        scenario="partial_finetune",
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
    )
    export_bab3_tables(
        hasil_freeze, folds_freeze, hasil_finetune, folds_finetune, args.output_dir
    )
    print_comparison_summary(hasil_freeze, hasil_finetune)

    # Buat arsip ZIP seluruh hasil eksperimen 3 partisi
    zip_base = os.path.join(
        os.path.dirname(os.path.abspath(args.output_dir)),
        "Hasil_Eksperimen_ResNet50_GradCAM_5Fold_3Partisi",
    )
    zip_file = shutil.make_archive(zip_base, "zip", args.output_dir)
    print(f"\nSeluruh hasil eksperimen 3 partisi tersimpan di: {zip_file}")
