import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import glob
import inspect
import json
import time
import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tensorflow as tf
from tensorflow.keras import layers, models
from ultralytics import YOLO
import gradio as gr

tf.get_logger().setLevel("ERROR")
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_WEIGHTS = os.path.join(BASE_DIR, "runs_cocoa", "yolov8n_cocoa_realtime", "weights", "best.pt")
CLS_WEIGHTS = os.path.join(BASE_DIR, "best_cocoa_weights.h5")
META_PATH = os.path.join(BASE_DIR, "best_model_meta.json")
CLASSES_PATH = os.path.join(BASE_DIR, "class_names.json")
IMG_SIZE = 224

if not os.path.exists(YOLO_WEIGHTS):
    raise FileNotFoundError(f"Model YOLO tidak ditemukan di: {YOLO_WEIGHTS}")
if not os.path.exists(CLS_WEIGHTS):
    raise FileNotFoundError(f"Bobot DenseNet tidak ditemukan di: {CLS_WEIGHTS}")

if os.path.exists(META_PATH):
    with open(META_PATH, "r", encoding="utf-8") as f:
        ARCH_NAME = json.load(f).get("architecture", "DenseNet121")
else:
    ARCH_NAME = "DenseNet121"

if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        CLASS_NAMES = json.load(f)
else:
    CLASS_NAMES = ["Bare", "Broken", "Good", "Moldy", "Slaty"]

NUM_CLASSES = len(CLASS_NAMES)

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

def build_classifier(backbone_type="DenseNet121"):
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
    try:
        model.load_weights(CLS_WEIGHTS)
    except ValueError:
        load_keras2_h5_weights(model, base_model, CLS_WEIGHTS)
    return model, base_model, preprocess_fn

yolo_detector = YOLO(YOLO_WEIGHTS)
classifier, base_model, preprocess_fn = build_classifier(ARCH_NAME)

# Warmup model agar inferensi pertama langsung cepat
classifier.predict(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), verbose=0)

CLASS_COLORS_RGB = {
    "Good": (34, 197, 94),      # Hijau
    "Bare": (59, 130, 246),     # Biru
    "Broken": (245, 158, 11),   # Oranye
    "Slaty": (168, 85, 247),    # Ungu
    "Moldy": (239, 68, 68),     # Merah
}

GRADE_INFO = {
    "Good": {
        "grade": "Grade A — Mutu Ekspor / Premium",
        "status": "LOLOS SORTIR (Terima Batch)",
        "harga_pct": 1.00,
        "harga": "100% Harga Dasar Standar",
        "tindakan": "Biji terfermentasi sempurna dan utuh. Siap masuk proses pengemasan atau roasting premium."
    },
    "Bare": {
        "grade": "Grade B — Biji Terkupas (Kulit Ari Lepas)",
        "status": "PISAHKAN (Sortir Lokal / Olahan Segera)",
        "harga_pct": 0.82,
        "harga": "± 80% – 85% Harga Standar",
        "tindakan": "Kulit ari terkelupas sehingga rentan oksidasi & kontaminasi. Prioritaskan untuk pengolahan pasta/lemak kakao lokal."
    },
    "Broken": {
        "grade": "Grade C — Biji Pecah / Sompel",
        "status": "PISAHKAN (Bahan Nib / Bubuk Kakao)",
        "harga_pct": 0.70,
        "harga": "± 65% – 75% Harga Standar",
        "tindakan": "Tidak memenuhi standar ekspor biji utuh karena mudah gosong saat roasting. Alihkan ke lini penggilingan bubuk kakao."
    },
    "Slaty": {
        "grade": "Reject Fermentasi — Biji Slaty (Keabu-abuan)",
        "status": "TOLAK / RE-FERMENTASI",
        "harga_pct": 0.45,
        "harga": "± 40% – 50% Harga Standar",
        "tindakan": "Fermentasi tidak sempurna sehingga rasa terlalu pahit/sepat. Kembalikan ke pemasok atau pisahkan dari batch utama."
    },
    "Moldy": {
        "grade": "Reject Mutu — Biji Berjamur (Kontaminasi)",
        "status": "TOLAK KERAS (Isolasi Segera)",
        "harga_pct": 0.00,
        "harga": "Rp 0 (Ditolak Pabrik)",
        "tindakan": "Risiko kontaminasi mikotoksin (Ochratoxin A) yang dapat merusak satu karung penuh jika tercampur."
    }
}

# ==============================================================================
# TAB 1: LIVE STREAM KAMERA REAL-TIME
# ==============================================================================
def process_live_stream(frame_rgb, conf_thresh):
    if frame_rgb is None:
        return None, "### Status: Klik ikon kamera di kotak kiri lalu tekan tombol mulai (*Record / Stream*)."

    t0 = time.time()
    H, W = frame_rgb.shape[:2]
    if W > 480:
        scale = 480.0 / W
        frame_rgb = cv2.resize(frame_rgb, (480, int(H * scale)), interpolation=cv2.INTER_AREA)

    annotated = frame_rgb.copy()
    H, W = annotated.shape[:2]

    pil_frame = Image.fromarray(frame_rgb)
    yolo_res = yolo_detector.predict(pil_frame, imgsz=640, conf=conf_thresh, iou=0.45, verbose=False)[0]

    boxes = []
    crops_batch = []
    for box in yolo_res.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            continue

        pad_x = max(3, int(round(bw * 0.12)))
        pad_y = max(3, int(round(bh * 0.12)))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(W, x2 + pad_x)
        cy2 = min(H, y2 + pad_y)

        crop_rgb = frame_rgb[cy1:cy2, cx1:cx2]
        if crop_rgb.size == 0:
            continue

        crop_resized = cv2.resize(crop_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        boxes.append((cx1, cy1, cx2, cy2))
        crops_batch.append(crop_resized.astype(np.float32))

    counts = {}
    if crops_batch:
        preds = classifier.predict(np.array(crops_batch, dtype=np.float32), verbose=0)
        for (x1, y1, x2, y2), prob_vec in zip(boxes, preds):
            best_idx = int(np.argmax(prob_vec))
            cls_name = CLASS_NAMES[best_idx]
            cls_conf = float(prob_vec[best_idx]) * 100.0

            counts[cls_name] = counts.get(cls_name, 0) + 1
            color = CLASS_COLORS_RGB.get(cls_name, (34, 197, 94))

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_name} {cls_conf:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 3, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    ms = (time.time() - t0) * 1000.0
    total_beans = sum(counts.values())

    if total_beans == 0:
        status_md = f"### Status: Menunggu Biji Kakao... (`{ms:.0f} ms/frame`)"
    elif counts.get("Moldy", 0) > 0:
        detail = ", ".join([f"**{k}**: {v}" for k, v in counts.items()])
        status_md = (
            f"### ⛔ TOLAK BATCH — Terdeteksi **{counts['Moldy']} Biji Berjamur (Moldy)**!\n"
            f"- **Komposisi:** {detail} (Total: {total_beans} biji) | **Waktu Proses GPU:** `{ms:.0f} ms`"
        )
    else:
        detail = ", ".join([f"**{k}**: {v}" for k, v in counts.items()])
        status_md = (
            f"### ✅ Batch Terpantau ({total_beans} Biji) | `{ms:.0f} ms`\n"
            f"- **Komposisi Mutu:** {detail}"
        )

    return annotated, status_md

# ==============================================================================
# TAB 2: JEPRET KAMERA HP / UPLOAD FOTO (LANCAR DI LINK PUBLIC + GRAD-CAM)
# ==============================================================================
def predict_single_tta(img_array):
    batch = np.expand_dims(img_array, axis=0)
    views = np.concatenate([
        batch,
        np.flip(batch, axis=2),
        np.flip(batch, axis=1),
        np.rot90(batch, k=1, axes=(1, 2)),
        np.rot90(batch, k=3, axes=(1, 2)),
    ], axis=0)
    preds = classifier.predict(views, verbose=0)
    return np.mean(preds, axis=0)

def generate_gradcam_overlay(img_array, target_class_idx=None):
    img_tensor = tf.convert_to_tensor(np.expand_dims(img_array, axis=0), dtype=tf.float32)
    prep_tensor = preprocess_fn(img_tensor)

    gap_layer = classifier.get_layer("gap")
    bn_layer = classifier.get_layer("head_bn")
    pred_layer = classifier.get_layer("predictions")

    with tf.GradientTape() as tape:
        conv_outputs = base_model(prep_tensor, training=False)
        tape.watch(conv_outputs)
        x = gap_layer(conv_outputs)
        x = bn_layer(x, training=False)
        preds = pred_layer(x)
        pred_index = tf.argmax(preds[0]) if target_class_idx is None else int(target_class_idx)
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

def analyze_photo(input_image, input_mode, conf_thresh):
    if input_image is None:
        return None, None, {}, "Silakan unggah foto atau jepret langsung dari kamera terlebih dahulu."

    pil_img = input_image.convert("RGB")
    if max(pil_img.size) > 1024:
        pil_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

    W, H = pil_img.size
    boxes = []

    if input_mode == "Hybrid Auto-Detect (YOLOv8 best.pt + DenseNet121)":
        res = yolo_detector.predict(pil_img, imgsz=640, conf=conf_thresh, iou=0.45, verbose=False)[0]
        for box in res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bw, bh = x2 - x1, y2 - y1
            if bw < 8 or bh < 8:
                continue
            pad_x = max(4, int(round(bw * 0.12)))
            pad_y = max(4, int(round(bh * 0.12)))
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(W, x2 + pad_x)
            cy2 = min(H, y2 + pad_y)
            boxes.append((cx1, cy1, cx2, cy2))

        row_bucket = max(20, H // 8)
        boxes.sort(key=lambda b: (b[1] // row_bucket, b[0]))

        if len(boxes) == 0:
            input_mode = "1 Biji Tunggal (Sudah di-Crop)"

    if input_mode == "1 Biji Tunggal (Sudah di-Crop)":
        resized = pil_img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        proc_arr = np.array(resized, dtype=np.float32)
        probs = predict_single_tta(proc_arr)
        best_idx = int(np.argmax(probs))
        gradcam_img = generate_gradcam_overlay(proc_arr, target_class_idx=best_idx)

        pred_class = CLASS_NAMES[best_idx]
        confidence = float(probs[best_idx]) * 100.0
        prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)}
        info = GRADE_INFO.get(pred_class, {"grade": pred_class, "status": "-", "harga": "-", "tindakan": "-"})

        report_md = (
            f"### Hasil Klasifikasi (1 Biji): **{pred_class}** ({confidence:.2f}%)\n"
            f"- **Klasifikasi Mutu:** {info['grade']}\n"
            f"- **Keputusan Sortir:** {info['status']}\n"
            f"- **Estimasi Nilai Beli:** {info['harga']}\n"
            f"- **Rekomendasi Penanganan:** {info['tindakan']}"
        )
        return np.array(pil_img), gradcam_img, prob_dict, report_md

    annotated = pil_img.copy()
    draw = ImageDraw.Draw(annotated)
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

    for idx, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        crop_pil = pil_img.crop((x1, y1, x2, y2)).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        proc_arr = np.array(crop_pil, dtype=np.float32)
        probs = predict_single_tta(proc_arr)
        best_idx = int(np.argmax(probs))
        gcam = generate_gradcam_overlay(proc_arr, target_class_idx=best_idx)

        pred_cls = CLASS_NAMES[best_idx]
        conf = float(probs[best_idx]) * 100.0

        counts[pred_cls] += 1
        avg_probs += probs
        total_value_score += GRADE_INFO.get(pred_cls, {}).get("harga_pct", 0.5)

        color = CLASS_COLORS_RGB.get(pred_cls, (34, 197, 94))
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
        batch_decision = f"⛔ **TOLAK / KARANTINA BATCH** — Ditemukan **{moldy_cnt} biji berjamur (Moldy)**."
    elif good_pct >= 80.0 and slaty_cnt == 0:
        batch_decision = f"✅ **LOLOS GRADE A EKSPOR** — {good_pct:.0f}% biji dalam kondisi utuh & terfermentasi sempurna."
    else:
        batch_decision = f"⚠️ **PERLU SORTIR ULANG** — Pisahkan biji `Bare`/`Broken`/`Slaty` sebelum masuk lini produksi utama."

    summary_dist = ", ".join([f"**{k}**: {v}" for k, v in counts.items() if v > 0])
    table_md = "\n".join([
        "| No. Biji | Prediksi Mutu | Keyakinan | Keputusan Sortir |",
        "| :---: | :---: | :---: | :--- |",
        *table_rows
    ])

    report_md = (
        f"### Ringkasan Batch Hybrid ({n_beans} Biji Terdeteksi YOLOv8 `best.pt`)\n"
        f"- **Keputusan Batch:** {batch_decision}\n"
        f"- **Komposisi Mutu:** {summary_dist}\n"
        f"- **Estimasi Nilai Beli Batch:** **± {est_batch_price:.1f}%** dari harga standar Grade A\n\n"
        f"#### Rincian Hasil Per Biji:\n"
        f"{table_md}"
    )
    return np.array(annotated), grid_gradcam, prob_dict, report_md

example_images = []
raw_test_dir = os.path.join(BASE_DIR, "Cocoa Beans.v1i.coco", "test")
if os.path.exists(raw_test_dir):
    raw_matches = sorted([
        p for p in glob.glob(os.path.join(raw_test_dir, "*"))
        if p.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    for p in raw_matches[:3]:
        example_images.append([p, "Hybrid Auto-Detect (YOLOv8 best.pt + DenseNet121)", 0.35])

with gr.Blocks(title="CocoaSort AI — Hybrid Real-Time & Photo") as demo:
    gr.Markdown(
        f"""
        # 🌱 CocoaSort AI — Hybrid Two-Stage Vision (`YOLOv8 best.pt` + `{ARCH_NAME}_Pro`)
        Pilih **Tab 1** untuk deteksi kamera *live*, atau **Tab 2** untuk jepret kamera HP / unggah foto (paling lancar di link publik HP + dilengkapi Grad-CAM).
        """
    )

    with gr.Tabs():
        # --- TAB 1: LIVE STREAM ---
        with gr.Tab("🎥 1. Live Kamera (Real-Time Stream)"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_params = inspect.signature(gr.Image.__init__).parameters
                    cam_in_kwargs = {
                        "sources": ["webcam"],
                        "streaming": True,
                        "type": "numpy",
                        "label": "1. Kamera Live (Klik Izinkan Kamera & Mulai)"
                    }
                    if "format" in img_params:
                        cam_in_kwargs["format"] = "jpeg"
                    if hasattr(gr, "WebcamOptions") and "webcam_options" in img_params:
                        try:
                            cam_in_kwargs["webcam_options"] = gr.WebcamOptions(
                                constraints={"width": {"ideal": 480}, "height": {"ideal": 360}}
                            )
                        except Exception:
                            pass

                    cam_input = gr.Image(**cam_in_kwargs)

                    conf_slider_live = gr.Slider(
                        minimum=0.15,
                        maximum=0.85,
                        value=0.40,
                        step=0.05,
                        label="Sensitivitas Deteksi Kotak (YOLO Confidence)"
                    )
                    btn_manual = gr.Button("Deteksi Frame Ini Sekarang", variant="secondary")

                with gr.Column(scale=1):
                    cam_out_kwargs = {
                        "type": "numpy",
                        "label": "2. Hasil Deteksi & Klasifikasi Real-Time"
                    }
                    if "format" in img_params:
                        cam_out_kwargs["format"] = "jpeg"
                    cam_output = gr.Image(**cam_out_kwargs)
                    status_output = gr.Markdown("### Status: Menunggu kamera diaktifkan...")

            stream_params = inspect.signature(cam_input.stream).parameters
            stream_kwargs = {
                "fn": process_live_stream,
                "inputs": [cam_input, conf_slider_live],
                "outputs": [cam_output, status_output],
            }
            if "stream_every" in stream_params:
                stream_kwargs["stream_every"] = 0.25
            if "show_progress" in stream_params:
                stream_kwargs["show_progress"] = "hidden"

            cam_input.stream(**stream_kwargs)

            btn_manual.click(
                fn=process_live_stream,
                inputs=[cam_input, conf_slider_live],
                outputs=[cam_output, status_output]
            )

        # --- TAB 2: JEPRET KAMERA HP / UPLOAD FOTO ---
        with gr.Tab("📸 2. Jepret / Upload Foto (Lancar di HP + Grad-CAM)"):
            with gr.Row():
                with gr.Column(scale=1):
                    photo_input = gr.Image(
                        sources=["upload", "webcam"],
                        type="pil",
                        label="1. Upload Foto Galeri atau Jepret Langsung dari Kamera HP"
                    )
                    mode_radio = gr.Radio(
                        choices=[
                            "Hybrid Auto-Detect (YOLOv8 best.pt + DenseNet121)",
                            "1 Biji Tunggal (Sudah di-Crop)"
                        ],
                        value="Hybrid Auto-Detect (YOLOv8 best.pt + DenseNet121)",
                        label="Mode Input Foto"
                    )
                    conf_slider_photo = gr.Slider(
                        minimum=0.15,
                        maximum=0.85,
                        value=0.35,
                        step=0.05,
                        label="Sensitivitas Deteksi Kotak (YOLO Confidence)"
                    )
                    btn_analyze_photo = gr.Button("Analisis Kualitas Biji", variant="primary")

                    if example_images:
                        gr.Examples(
                            examples=example_images,
                            inputs=[photo_input, mode_radio, conf_slider_photo],
                            label="Contoh Sampel Uji Cepat (Klik untuk Menguji)"
                        )

                with gr.Column(scale=1):
                    photo_detected = gr.Image(type="numpy", label="2. Hasil Deteksi YOLOv8 & Klasifikasi DenseNet121")
                    photo_gradcam = gr.Image(type="numpy", label="3. Visualisasi Area Fokus Model (Grad-CAM)")
                    photo_probs = gr.Label(num_top_classes=5, label="4. Distribusi Probabilitas Kelas")
                    photo_report = gr.Markdown(label="5. Rekomendasi Sortir & Nilai Mutu")

            btn_analyze_photo.click(
                fn=analyze_photo,
                inputs=[photo_input, mode_radio, conf_slider_photo],
                outputs=[photo_detected, photo_gradcam, photo_probs, photo_report]
            )

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        inbrowser=True,
        theme=gr.themes.Soft()
    )