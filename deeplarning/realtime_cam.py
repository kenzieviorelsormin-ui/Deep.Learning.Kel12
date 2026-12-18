import os
import cv2
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "runs_cocoa", "yolov8n_cocoa_realtime", "weights", "best.pt")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model '{MODEL_PATH}' belum ada. Jalankan train_yolo.py terlebih dahulu!")

model = YOLO(MODEL_PATH)

# Warna kotak BGR (OpenCV) untuk masing-masing mutu biji kakao
CLASS_COLORS = {
    "Good": (94, 197, 34),      # Hijau
    "Bare": (246, 130, 59),     # Biru
    "Broken": (11, 158, 245),   # Oranye
    "Slaty": (247, 85, 168),    # Ungu
    "Moldy": (68, 68, 239),     # Merah
}

# Ganti 0 dengan 1 atau 2 jika memakai kamera eksternal / DroidCam HP
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Kamera aktif! Tekan tombol 'Q' di jendela video untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari kamera.")
        break

    # Inferensi real-time (conf=0.45 menyaring deteksi ragu-ragu)
    results = model.predict(frame, imgsz=640, conf=0.45, verbose=False)[0]

    counts = {}
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        conf = float(box.conf[0]) * 100.0
        cls_name = model.names[cls_id]

        counts[cls_name] = counts.get(cls_name, 0) + 1
        color = CLASS_COLORS.get(cls_name, (0, 255, 0))

        # Gambar bounding box dan label
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Panel ringkasan status sortir di pojok kiri atas
    total_beans = sum(counts.values())
    if total_beans == 0:
        status_txt = "Menunggu Biji Kakao di Area Kamera..."
        banner_col = (60, 60, 60)
    elif counts.get("Moldy", 0) > 0:
        status_txt = f"TOLAK BATCH! Terdeteksi {counts['Moldy']} Biji Berjamur (Moldy)"
        banner_col = (40, 40, 220)
    else:
        summary = " | ".join([f"{k}: {v}" for k, v in counts.items()])
        status_txt = f"Total: {total_beans} biji ({summary})"
        banner_col = (45, 140, 45)

    cv2.rectangle(frame, (10, 10), (min(frame.shape[1] - 10, 820), 52), banner_col, -1)
    cv2.putText(frame, status_txt, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("CocoaSort AI - Real-Time Computer Vision", frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
        break

cap.release()
cv2.destroyAllWindows()