import glob
import json
import os
import h5py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import tensorflow as tf
from tensorflow.keras import layers, models
import gradio as gr

tf.get_logger().setLevel("ERROR")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = 224

# 1. Muat metadata arsitektur terbaik & daftar nama kelas
meta_path = os.path.join(BASE_DIR, "best_model_meta.json")
classes_path = os.path.join(BASE_DIR, "class_names.json")
weights_path = os.path.join(BASE_DIR, "best_cocoa_weights.h5")

if os.path.exists(meta_path):
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    ARCH_NAME = meta.get("architecture", "DenseNet121")
    TEST_ACC = meta.get("test_accuracy_tta", 94.20)
else:
    ARCH_NAME = "DenseNet121"
    TEST_ACC = 94.20

if os.path.exists(classes_path):
    with open(classes_path, "r", encoding="utf-8") as f:
        CLASS_NAMES = json.load(f)
else:
    CLASS_NAMES = ["Bare", "Broken", "Good", "Moldy", "Slaty"]

NUM_CLASSES = len(CLASS_NAMES)

# Loader kompatibilitas bobot H5 antara Keras 2 (tf_gpu) dan Keras 3 (venv_titanic)
def load_keras2_h5_weights(model, base_model, h5_path):
    weight_map = {}

    def collect_datasets(group, rel_prefix=""):
        for key in group.keys():
            item = group[key]
            curr_path = f"{rel_prefix}/{key}" if rel_prefix else key
            if isinstance(item, h5py.Dataset):
                parts = curr_path.split("/")
                var_name = parts[-1].split(":")[0]
                layer_parts = parts[:-1]
                if len(layer_parts) >= 2 and len(layer_parts) % 2 == 0:
                    half = len(layer_parts) // 2
                    if layer_parts[:half] == layer_parts[half:]:
                        layer_parts = layer_parts[:half]
                k2_layer = "/".join(layer_parts)
                k3_layer = k2_layer.replace("/", "_")
                weight_map[(k3_layer, var_name)] = np.array(item)
            elif isinstance(item, h5py.Group):
                collect_datasets(item, curr_path)

    with h5py.File(h5_path, "r") as f:
        for top_key in f.keys():
            if top_key in ("densenet121", "efficientnetb0"):
                collect_datasets(f[top_key])
            else:
                collect_datasets(f[top_key], top_key)

    all_layers = list(base_model.layers) + [
        l for l in model.layers if l.name not in ("densenet121", "efficientnetb0")
    ]
    for layer in all_layers:
        if not layer.weights:
            continue
        new_weights = []
        for w in layer.weights:
            w_short = w.name.split("/")[-1].split(":")[0]
            key = (layer.name, w_short)
            if key not in weight_map:
                raise KeyError(f"Weight {key} tidak ditemukan di file H5.")
            new_weights.append(weight_map[key])
        layer.set_weights(new_weights)

# 2. Rekonstruksi arsitektur yang identik dengan notebook training v3 Pro
def build_inference_model(backbone_type="DenseNet121"):
    data_aug = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.25),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="data_augmentation")

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = data_aug(inputs)

    if backbone_type == "EfficientNetB0":
        base_model = tf.keras.applications.EfficientNetB0(
            include_top=False, weights=None, input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
        feat_maps = base_model(x, training=False)
        preprocess_fn = lambda t: t
    else:
        base_model = tf.keras.applications.DenseNet121(
            include_top=False, weights=None, input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
        x = layers.Rescaling(1.0 / 255.0)(x)
        x = layers.Normalization(
            axis=-1,
            mean=[0.485, 0.456, 0.406],
            variance=[0.229**2, 0.224**2, 0.225**2]
        )(x)
        feat_maps = base_model(x, training=False)
        preprocess_fn = tf.keras.applications.densenet.preprocess_input

    x = layers.GlobalAveragePooling2D(name="gap")(feat_maps)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.4, name="head_drop")(x)
    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="predictions"
    )(x)

    model = models.Model(inputs, outputs, name=f"{backbone_type}_Pro")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"File bobot '{weights_path}' tidak ditemukan. Pastikan app.py berada di folder yang sama dengan best_cocoa_weights.h5."
        )

    try:
        model.load_weights(weights_path)
    except ValueError:
        load_keras2_h5_weights(model, base_model, weights_path)

    return model, base_model, preprocess_fn

model, base_model, preprocess_fn = build_inference_model(ARCH_NAME)

# 3. Preprocessing Smart Letterbox Padding (menjaga rasio bentuk biji)
def resize_with_smart_pad(pil_img, target_size=224):
    img = pil_img.convert("RGB")
    arr = np.array(img)
    border_pixels = np.concatenate([
        arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]
    ], axis=0)
    bg_color = tuple(np.median(border_pixels, axis=0).astype(np.uint8).tolist())

    w, h = img.size
    scale = target_size / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (target_size, target_size), bg_color)
    paste_x = (target_size - new_w) // 2
    paste_y = (target_size - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return np.array(canvas, dtype=np.float32)

# 4. Deteksi & Pemotongan Otomatis Setiap Biji (Tahan Biji Kecil & Pencahayaan Nampan)
def detect_individual_beans(pil_img):
    img = pil_img.convert("RGB")
    W, H = img.size
    arr = np.array(img, dtype=np.float32)

    # Estimasi pencahayaan lokal nampan + warna dasar interior (inset 10%)
    small_w, small_h = max(16, W // 16), max(16, H // 16)
    bg_local = np.array(
        img.resize((small_w, small_h), Image.Resampling.BILINEAR).resize((W, H), Image.Resampling.BILINEAR),
        dtype=np.float32
    )

    in_y1, in_y2 = max(1, H // 10), min(H - 1, H - H // 10)
    in_x1, in_x2 = max(1, W // 10), min(W - 1, W - W // 10)
    ring = np.concatenate([
        arr[in_y1:in_y1 + 8, in_x1:in_x2].reshape(-1, 3),
        arr[in_y2 - 8:in_y2, in_x1:in_x2].reshape(-1, 3),
        arr[in_y1:in_y2, in_x1:in_x1 + 8].reshape(-1, 3),
        arr[in_y1:in_y2, in_x2 - 8:in_x2].reshape(-1, 3),
    ], axis=0)
    bright_ring = ring[np.mean(ring, axis=1) > 70]
    global_bg = np.median(bright_ring if len(bright_ring) > 20 else ring, axis=0)

    dist_global = np.linalg.norm(arr - global_bg, axis=-1)
    dist_local = np.linalg.norm(arr - bg_local, axis=-1)
    dist = 0.65 * dist_global + 0.35 * dist_local

    # Hitung Otsu threshold hanya dari area interior foto
    int_dist = dist[in_y1:in_y2, in_x1:in_x2]
    hist, bin_edges = np.histogram(int_dist.ravel(), bins=256)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(w1, 1)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(w2[::-1], 1))[::-1]
    var_between = w1[:-1] * w2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    otsu_thresh = max(22.0, float(bin_centers[np.argmax(var_between)]))

    mask = dist > otsu_thresh

    # Hapus bingkai/bayangan gelap pekat yang menempel di pinggir gambar
    lum = np.mean(arr, axis=-1)
    dark_mask = lum < 45.0
    dark_labeled, n_dark = ndimage.label(dark_mask)
    for d_idx in range(1, n_dark + 1):
        dy, dx = np.where(dark_labeled == d_idx)
        if dx.min() <= 3 or dx.max() >= W - 4 or dy.min() <= 3 or dy.max() >= H - 4:
            mask[dark_labeled == d_idx] = False

    # Morfologi halus (3x3) agar biji berukuran kecil di nampan lebar tidak terhapus
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
    k_close = max(3, int(round(min(H, W) * 0.008)) | 1)
    mask = ndimage.binary_closing(mask, structure=np.ones((k_close, k_close)))

    labeled, num_features = ndimage.label(mask)
    min_area = max(60, (H * W) * 0.0008)
    max_area = (H * W) * 0.25
    boxes = []
    for idx in range(1, num_features + 1):
        ys, xs = np.where(labeled == idx)
        area = len(xs)
        if area < min_area or area > max_area:
            continue
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6:
            continue
        aspect = max(bw / bh, bh / bw)
        if aspect > 3.8:
            continue
        # Abaikan garis tepi nampan memanjang di pinggir foto
        if (bw > W * 0.65 and (y1 <= 5 or y2 >= H - 6)) or (bh > H * 0.65 and (x1 <= 5 or x2 >= W - 6)):
            continue

        pad_x = max(4, int(bw * 0.12))
        pad_y = max(4, int(bh * 0.12))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(W, x2 + pad_x)
        cy2 = min(H, y2 + pad_y)
        boxes.append((cx1, cy1, cx2, cy2))

    row_bucket = max(20, H // 8)
    boxes.sort(key=lambda b: (b[1] // row_bucket, b[0]))
    return boxes

# 5. Prediksi dengan Test-Time Augmentation (5 sudut pandang)
def predict_single_tta(img_array):
    batch = np.expand_dims(img_array, axis=0)
    views = np.concatenate([
        batch,
        np.flip(batch, axis=2),
        np.flip(batch, axis=1),
        np.rot90(batch, k=1, axes=(1, 2)),
        np.rot90(batch, k=3, axes=(1, 2)),
    ], axis=0)
    preds = model.predict(views, verbose=0)
    return np.mean(preds, axis=0)

# 6. Visualisasi Explainable AI (Grad-CAM Heatmap)
def generate_gradcam_overlay(img_array):
    img_tensor = tf.convert_to_tensor(np.expand_dims(img_array, axis=0), dtype=tf.float32)
    prep_tensor = preprocess_fn(img_tensor)

    gap_layer = model.get_layer("gap")
    bn_layer = model.get_layer("head_bn")
    pred_layer = model.get_layer("predictions")

    with tf.GradientTape() as tape:
        conv_outputs = base_model(prep_tensor, training=False)
        tape.watch(conv_outputs)
        x = gap_layer(conv_outputs)
        x = bn_layer(x, training=False)
        preds = pred_layer(x)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    heatmap_resized = np.array(
        Image.fromarray(np.uint8(255 * heatmap.numpy())).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    ) / 255.0

    jet_colors = plt.get_cmap("jet")(heatmap_resized)[:, :, :3]
    overlay = np.clip((0.58 * (img_array / 255.0) + 0.42 * jet_colors) * 255.0, 0, 255).astype(np.uint8)
    return overlay

# 7. Informasi Bisnis & Standar Sortir Industri Kakao
GRADE_INFO = {
    "Good": {
        "grade": "Grade A — Mutu Ekspor / Premium",
        "status": "LOLOS SORTIR (Terima Batch)",
        "harga_pct": 1.00,
        "harga": "100% Harga Dasar Standar",
        "color": (34, 197, 94),
        "tindakan": "Biji terfermentasi sempurna dan utuh. Siap masuk proses pengemasan atau roasting premium."
    },
    "Bare": {
        "grade": "Grade B — Biji Terkupas (Kulit Ari Lepas)",
        "status": "PISAHKAN (Sortir Lokal / Olahan Segera)",
        "harga_pct": 0.82,
        "harga": "± 80% – 85% Harga Standar",
        "color": (59, 130, 246),
        "tindakan": "Kulit ari terkelupas sehingga rentan oksidasi & kontaminasi. Prioritaskan untuk pengolahan pasta/lemak kakao lokal."
    },
    "Broken": {
        "grade": "Grade C — Biji Pecah / Sompel",
        "status": "PISAHKAN (Bahan Nib / Bubuk Kakao)",
        "harga_pct": 0.70,
        "harga": "± 65% – 75% Harga Standar",
        "color": (245, 158, 11),
        "tindakan": "Tidak memenuhi standar ekspor biji utuh karena mudah gosong saat roasting. Alihkan ke lini penggilingan bubuk kakao."
    },
    "Slaty": {
        "grade": "Reject Fermentasi — Biji Slaty (Keabu-abuan)",
        "status": "TOLAK / RE-FERMENTASI",
        "harga_pct": 0.45,
        "harga": "± 40% – 50% Harga Standar",
        "color": (168, 85, 247),
        "tindakan": "Fermentasi tidak sempurna sehingga rasa terlalu pahit/sepat. Kembalikan ke pemasok atau pisahkan dari batch utama."
    },
    "Moldy": {
        "grade": "Reject Mutu — Biji Berjamur (Kontaminasi)",
        "status": "TOLAK KERAS (Isolasi Segera)",
        "harga_pct": 0.00,
        "harga": "Rp 0 (Ditolak Pabrik)",
        "color": (239, 68, 68),
        "tindakan": "Risiko kontaminasi mikotoksin (Ochratoxin A) yang dapat merusak satu karung penuh jika tercampur."
    }
}

def make_bean_grid_visual(gradcam_list, titles):
    if not gradcam_list:
        return None
    if len(gradcam_list) == 1:
        return gradcam_list[0]
    cols = min(3, len(gradcam_list))
    rows = (len(gradcam_list) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        if i < len(gradcam_list):
            ax.imshow(gradcam_list[i])
            ax.set_title(titles[i], fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf

def analyze_cocoa_bean(input_image, input_mode):
    if input_image is None:
        return None, None, {}, "Silakan unggah foto biji kakao terlebih dahulu."

    boxes = []
    if input_mode == "Auto-Detect Banyak Biji (Foto Nampan / Kolektif)":
        boxes = detect_individual_beans(input_image)
        if len(boxes) == 0:
            input_mode = "1 Biji Tunggal (Sudah di-Crop)"

    if input_mode == "1 Biji Tunggal (Sudah di-Crop)":
        processed_arr = resize_with_smart_pad(input_image, IMG_SIZE)
        probs = predict_single_tta(processed_arr)
        gradcam_img = generate_gradcam_overlay(processed_arr)

        best_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[best_idx]
        confidence = float(probs[best_idx]) * 100.0
        prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)}

        info = GRADE_INFO.get(pred_class, {
            "grade": pred_class, "status": "Terdeteksi", "harga": "-", "tindakan": "-"
        })

        qc_alert = ""
        if confidence < 60.0:
            qc_alert = (
                f"### ⚠️ PERINGATAN QUALITY CONTROL: PERLU VERIFIKASI MANUAL\n"
                f"Tingkat keyakinan model hanya **{confidence:.2f}%** (di bawah ambang batas 60%). "
                f"Operator disarankan memeriksa fisik biji secara langsung atau mengambil ulang foto dengan pencahayaan lebih jelas.\n\n---\n"
            )

        report_md = (
            f"{qc_alert}"
            f"### Hasil Klasifikasi (1 Biji): **{pred_class}** ({confidence:.2f}%)\n"
            f"- **Klasifikasi Mutu:** {info['grade']}\n"
            f"- **Keputusan Sortir:** {info['status']}\n"
            f"- **Estimasi Nilai Beli:** {info['harga']}\n"
            f"- **Rekomendasi Penanganan:** {info['tindakan']}"
        )
        return np.array(input_image.convert("RGB")), gradcam_img, prob_dict, report_md

    # --- MODE AUTO-DETECT: Potong & Klasifikasi Setiap Biji yang Terdeteksi (1 maupun banyak) ---
    annotated = input_image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    W, H = annotated.size
    line_w = max(2, min(W, H) // 130)

    try:
        font = ImageFont.truetype("arial.ttf", max(13, min(W, H) // 26))
    except Exception:
        font = ImageFont.load_default()

    counts = {cls: 0 for cls in CLASS_NAMES}
    avg_probs = np.zeros(NUM_CLASSES, dtype=np.float32)
    gradcams = []
    titles = []
    table_rows = []
    total_value_score = 0.0
    low_conf_count = 0

    for idx, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        crop_pil = input_image.crop((x1, y1, x2, y2))
        proc_arr = resize_with_smart_pad(crop_pil, IMG_SIZE)
        probs = predict_single_tta(proc_arr)
        gcam = generate_gradcam_overlay(proc_arr)

        best_idx = int(np.argmax(probs))
        pred_cls = CLASS_NAMES[best_idx]
        conf = float(probs[best_idx]) * 100.0

        counts[pred_cls] += 1
        avg_probs += probs
        total_value_score += GRADE_INFO.get(pred_cls, {}).get("harga_pct", 0.5)
        if conf < 60.0:
            low_conf_count += 1

        color = GRADE_INFO.get(pred_cls, {}).get("color", (34, 197, 94))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        label_txt = f"#{idx} {pred_cls} ({conf:.0f}%)"
        bbox_txt = draw.textbbox((x1, max(0, y1 - 22)), label_txt, font=font)
        draw.rectangle([bbox_txt[0] - 2, bbox_txt[1] - 2, bbox_txt[2] + 4, bbox_txt[3] + 2], fill=color)
        draw.text((x1 + 1, max(0, y1 - 22)), label_txt, fill=(255, 255, 255), font=font)

        gradcams.append(gcam)
        titles.append(f"Biji #{idx}: {pred_cls} ({conf:.1f}%)")
        status_short = GRADE_INFO.get(pred_cls, {}).get("status", "-")
        table_rows.append(f"| #{idx} | **{pred_cls}** | {conf:.1f}% | {status_short} |")

    n_beans = len(boxes)
    avg_probs /= max(1, n_beans)
    prob_dict = {CLASS_NAMES[i]: float(avg_probs[i]) for i in range(NUM_CLASSES)}
    grid_gradcam = make_bean_grid_visual(gradcams, titles)

    est_batch_price = (total_value_score / n_beans) * 100.0
    moldy_cnt = counts.get("Moldy", 0)
    slaty_cnt = counts.get("Slaty", 0)
    good_pct = (counts.get("Good", 0) / n_beans) * 100.0

    if moldy_cnt > 0:
        batch_decision = f"⛔ **TOLAK / KARANTINA BATCH** — Ditemukan **{moldy_cnt} biji berjamur (Moldy)** yang berisiko mencemari seluruh karung dengan mikotoksin."
    elif good_pct >= 80.0 and slaty_cnt == 0:
        batch_decision = f"✅ **LOLOS GRADE A EKSPOR** — {good_pct:.0f}% biji dalam kondisi utuh & terfermentasi sempurna."
    else:
        batch_decision = f"⚠️ **PERLU SORTIR ULANG** — Pisahkan biji `Bare`/`Broken`/`Slaty` sebelum masuk lini produksi utama."

    qc_note = ""
    if low_conf_count > 0:
        qc_note = f"\n> ⚠️ **Catatan QC:** Terdapat **{low_conf_count} biji** dengan tingkat keyakinan < 60% yang disarankan dicek manual.\n"

    summary_dist = ", ".join([f"**{k}**: {v}" for k, v in counts.items() if v > 0])
    table_md = "\n".join([
        "| No. Biji | Prediksi Mutu | Keyakinan | Keputusan Sortir |",
        "| :---: | :---: | :---: | :--- |",
        *table_rows
    ])

    report_md = (
        f"### Ringkasan Batch ({n_beans} Biji Terdeteksi Otomatis)\n"
        f"- **Keputusan Batch:** {batch_decision}\n"
        f"- **Komposisi Mutu:** {summary_dist}\n"
        f"- **Estimasi Nilai Beli Batch:** **± {est_batch_price:.1f}%** dari harga standar Grade A\n"
        f"{qc_note}\n"
        f"#### Rincian Hasil Per Biji:\n"
        f"{table_md}"
    )
    return np.array(annotated), grid_gradcam, prob_dict, report_md

# 8. Ambil contoh gambar otomatis (prioritaskan foto nampan banyak biji & single-crop)
example_images = []
raw_test_dir = os.path.join(BASE_DIR, "Cocoa Beans.v1i.coco", "test")
if os.path.exists(raw_test_dir):
    raw_matches = sorted([
        p for p in glob.glob(os.path.join(raw_test_dir, "*"))
        if p.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    multi_candidates = []
    single_tray_candidates = []
    for p in raw_matches[:40]:
        try:
            with Image.open(p) as im:
                n_det = len(detect_individual_beans(im))
            if n_det >= 3:
                multi_candidates.append(p)
            elif n_det >= 1:
                single_tray_candidates.append(p)
        except Exception:
            pass
    for p in (multi_candidates[:2] if multi_candidates else single_tray_candidates[:2]):
        example_images.append([p, "Auto-Detect Banyak Biji (Foto Nampan / Kolektif)"])

cls_test_dir = os.path.join(BASE_DIR, "cocoa_cls", "test")
if os.path.exists(cls_test_dir):
    for cls in CLASS_NAMES:
        matches = sorted(glob.glob(os.path.join(cls_test_dir, cls, "*")))
        if matches:
            example_images.append([matches[0], "1 Biji Tunggal (Sudah di-Crop)"])

# 9. Antarmuka Aplikasi Web Gradio
with gr.Blocks(title="CocoaSort AI — Sistem Sortir Kualitas Biji Kakao") as demo:
    gr.Markdown(
        f"""
        # 🌱 CocoaSort AI — Sistem Klasifikasi & Sortir Kualitas Biji Kakao
        **Model Aktif:** `{ARCH_NAME}_Pro` (+5-View TTA & Grad-CAM) | **Akurasi Pengujian:** `{TEST_ACC:.2f}%`  
        Mendukung analisis **foto banyak biji sekaligus (Auto-Detect & Crop per biji)** maupun **foto 1 biji tunggal**, lengkap dengan visualisasi fokus cacat (*Grad-CAM*) dan estimasi nilai sortir.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="1. Unggah Foto Biji Kakao")
            mode_radio = gr.Radio(
                choices=[
                    "Auto-Detect Banyak Biji (Foto Nampan / Kolektif)",
                    "1 Biji Tunggal (Sudah di-Crop)"
                ],
                value="Auto-Detect Banyak Biji (Foto Nampan / Kolektif)",
                label="Mode Input Foto"
            )
            btn_predict = gr.Button("Analisis Kualitas Biji", variant="primary")
            if example_images:
                gr.Examples(
                    examples=example_images,
                    inputs=[img_input, mode_radio],
                    label="Contoh Sampel Uji Cepat (Klik untuk Menguji)"
                )

        with gr.Column(scale=1):
            img_detected = gr.Image(type="numpy", label="2. Hasil Deteksi & Klasifikasi Per Biji")
            img_gradcam = gr.Image(type="numpy", label="3. Visualisasi Area Fokus Model (Grad-CAM)")
            lbl_probs = gr.Label(num_top_classes=5, label="4. Distribusi Probabilitas Kelas")
            md_report = gr.Markdown(label="5. Rekomendasi Sortir & Nilai Mutu")

    btn_predict.click(
        fn=analyze_cocoa_bean,
        inputs=[img_input, mode_radio],
        outputs=[img_detected, img_gradcam, lbl_probs, md_report]
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True, theme=gr.themes.Soft())