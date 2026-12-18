import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import time
import cv2
import h5py
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from ultralytics import YOLO

# Batasi alokasi awal VRAM TensorFlow agar PyTorch (YOLOv8 best.pt) & DenseNet berbagi GPU dengan mulus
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
    return model

print("[1/2] Memuat Detektor Lokasi Biji (YOLOv8n best.pt)...")
yolo_detector = YOLO(YOLO_WEIGHTS)

print(f"[2/2] Memuat Klasifikator Mutu ({ARCH_NAME}_Pro best_cocoa_weights.h5)...")
classifier = build_classifier(ARCH_NAME)

# Warmup agar frame pertama langsung berjalan cepat tanpa lag
_dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
classifier.predict(_dummy, verbose=0)

CLASS_COLORS = {
    "Good": (94, 197, 34),      # Hijau
    "Bare": (246, 130, 59),     # Biru
    "Broken": (11, 158, 245),   # Oranye
    "Slaty": (247, 85, 168),    # Ungu
    "Moldy": (68, 68, 239),     # Merah
}

cam_index = 0
cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

conf_thresh = 0.40
prev_time = time.time()

print("\n[AKTIF] Hybrid Real-Time Vision (YOLOv8 best.pt + DenseNet121) berjalan!")
print("Kontrol Keyboard: [Q] Keluar | [S] Simpan Foto | [+] / [-] Ubah Sensitivitas Kotak YOLO")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari kamera.")
        break

    H, W = frame.shape[:2]

    # TAHAP 1: YOLOv8 (best.pt) mencari koordinat semua biji di layar
    yolo_res = yolo_detector.predict(frame, imgsz=640, conf=conf_thresh, iou=0.45, verbose=False)[0]

    boxes = []
    crops_batch = []
    for box in yolo_res.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        bw, bh = x2 - x1, y2 - y1
        if bw < 10 or bh < 10:
            continue

        # Padding 12% agar tepi biji utuh seperti sampel training DenseNet121
        pad_x = max(4, int(round(bw * 0.12)))
        pad_y = max(4, int(round(bh * 0.12)))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(W, x2 + pad_x)
        cy2 = min(H, y2 + pad_y)

        crop_bgr = frame[cy1:cy2, cx1:cx2]
        if crop_bgr.size == 0:
            continue

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crop_resized = cv2.resize(crop_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        boxes.append((cx1, cy1, cx2, cy2))
        crops_batch.append(crop_resized.astype(np.float32))

    # TAHAP 2: DenseNet121_Pro mengklasifikasikan semua potongan biji sekaligus dalam 1 batch GPU
    counts = {}
    if crops_batch:
        preds = classifier.predict(np.array(crops_batch, dtype=np.float32), verbose=0)
        for (x1, y1, x2, y2), prob_vec in zip(boxes, preds):
            best_idx = int(np.argmax(prob_vec))
            cls_name = CLASS_NAMES[best_idx]
            cls_conf = float(prob_vec[best_idx]) * 100.0

            counts[cls_name] = counts.get(cls_name, 0) + 1
            color = CLASS_COLORS.get(cls_name, (0, 255, 0))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_name} {cls_conf:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

    curr_time = time.time()
    fps = 1.0 / max(1e-5, curr_time - prev_time)
    prev_time = curr_time

    total_beans = sum(counts.values())
    if total_beans == 0:
        status_txt = f"Menunggu Biji Kakao... | FPS: {fps:.1f} | Conf YOLO: {conf_thresh:.2f}"
        banner_col = (55, 55, 55)
    elif counts.get("Moldy", 0) > 0:
        status_txt = f"TOLAK BATCH! {counts['Moldy']} Moldy Terdeteksi | Total: {total_beans} | FPS: {fps:.1f}"
        banner_col = (40, 40, 220)
    
    else:
        summary = " | ".join([f"{k}: {v}" for k, v in counts.items()])
        status_txt = f"Total: {total_beans} ({summary}) | FPS: {fps:.1f}"
        banner_col = (45, 145, 45)

    cv2.rectangle(frame, (10, 10), (min(W - 10, 960), 54), banner_col, -1)
    cv2.putText(frame, status_txt, (20, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)

    cv2.imshow("CocoaSort AI - Hybrid Real-Time (YOLOv8 best.pt + DenseNet121)", frame)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), ord("Q")):
        break
    elif key in (ord("s"), ord("S")):
        out_snap = os.path.join(BASE_DIR, f"capture_hybrid_{int(time.time())}.jpg")
        cv2.imwrite(out_snap, frame)
        print(f"[SAVED] Screenshot disimpan ke: {out_snap}")
    elif key in (ord("+"), ord("=")):
        conf_thresh = min(0.85, round(conf_thresh + 0.05, 2))
    elif key in (ord("-"), ord("_")):
        conf_thresh = max(0.15, round(conf_thresh - 0.05, 2))
    elif key in (ord("c"), ord("C")):
        cap.release()
        cam_index = (cam_index + 1) % 4
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cam_index = 0
            cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print(f"[CAMERA] Beralih ke sumber kamera indeks: {cam_index}") 

cap.release()
cv2.destroyAllWindows()