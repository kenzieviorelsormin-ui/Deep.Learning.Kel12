# cocoaAI: Klasifikasi dan Deteksi Mutu Biji Kakao

Proyek mata kuliah Deep Learning (Kelompok 12), repositori `Deep.Learning.Kel12`.

cocoaAI mengelompokkan biji kakao ke dalam lima kelas mutu: **Bare, Broken, Good, Moldy, Slaty**. Proyek ini terdiri atas dua bagian:

1. **Klasifikasi citra.** Beberapa model CNN dilatih dan dibandingkan: CNN kustom (v1 dan tuned), MobileNetV2 (fine-tuned), DenseNet121, dan EfficientNetB0. Model terbaik, **DenseNet121**, mencapai **akurasi uji 94,2%** dengan test-time augmentation (berdasarkan `best_model_meta.json`). Sampel Grad-CAM disertakan untuk interpretabilitas.
2. **Deteksi real-time.** Model **YOLOv8n** mendeteksi dan menentukan mutu biji kakao pada aliran video webcam. Pada data validasi, model mencapai mAP50 ≈ 1,0 dan mAP50-95 ≈ 0,96 setelah 60 epoch (`runs_cocoa/yolov8n_cocoa_realtime/results.csv`).

Dataset yang digunakan adalah "Cocoa Beans v1" dari Roboflow dengan format COCO.

## Struktur Repositori

Seluruh berkas proyek berada di folder `deeplarning/` (penulisan mengikuti nama folder di repositori).

```
deeplarning/
├── train_cocoa_beans_v1.ipynb        # Notebook v1: baseline CNN
├── train_cocoa_beans-v2.ipynb        # Notebook v2
├── train_cocoa_beans-v3-pro.ipynb    # Notebook v3: model pro (DenseNet121, EfficientNetB0, ...)
├── train_yolo.py                     # Konversi COCO -> YOLO + pelatihan YOLOv8n
├── crop_coco.py                      # Memotong kotak COCO menjadi folder per kelas (cocoa_cls/)
├── app.py                            # Aplikasi Gradio: klasifikasi citra (DenseNet121)
├── app_realtime_gradio.py            # Aplikasi Gradio: versi real-time
├── realtime_cam.py                   # Deteksi webcam dengan YOLOv8n
├── realtime_hybrid.py                # Pipeline real-time hibrida
├── class_names.json                  # Label kelas
├── best_model_meta.json              # Arsitektur terbaik + akurasi uji
│
├── Cocoa Beans.v1i.coco/             # Dataset mentah (Roboflow, format COCO): train / valid / test
├── cocoa_cls/                        # Citra hasil potongan per kelas untuk klasifikasi
├── cocoa_yolo_dataset/               # Dataset hasil konversi ke format YOLO
│
├── best_cocoa_weights.h5             # Bobot model terbaik (DenseNet121)
├── densenet_pro_weights.h5           # Bobot DenseNet121
├── efficientnet_pro_weights.h5       # Bobot EfficientNetB0
├── efficientnet_pro.keras            # Berkas model EfficientNetB0
├── cocoa_model.keras                 # Model Keras tersimpan
├── baseline_cnn*.keras               # Baseline CNN kustom (v1, tuned)
├── yolov8n.pt                        # Bobot dasar YOLOv8n (pretrained)
├── runs_cocoa/
│   ├── yolov8n_cocoa_realtime/       # Hasil pelatihan YOLO: weights/best.pt, kurva, results.csv
│   └── yolov8n_cocoa_realtime.zip    # Salinan terkompresi dari hasil pelatihan YOLO
│
└── cm_*.png, progress_*.png, gradcam_samples.png   # Confusion matrix, kurva pelatihan, Grad-CAM
```

## Cara Menjalankan

**Kebutuhan:** Python 3.9+ dengan `tensorflow`, `h5py`, `numpy`, `scipy`, `pillow`, `matplotlib`, `scikit-learn`, `gradio`, `ultralytics`, dan `opencv-python`. Instal dengan:

```bash
pip install tensorflow h5py numpy scipy pillow matplotlib scikit-learn gradio ultralytics opencv-python
```

**Notebook.** Buka `deeplarning/train_cocoa_beans-v3-pro.ipynb` (atau v1/v2) di Jupyter atau Google Colab, lalu jalankan sel secara berurutan. Periksa kembali path dataset pada sel-sel awal.

**Memuat model klasifikasi yang telah dilatih:**

```python
import tensorflow as tf
model = tf.keras.models.load_model("deeplarning/cocoa_model.keras")
```

Berkas `.h5` hanya berisi bobot. Bangun ulang arsitektur yang sesuai (lihat `app.py` dan notebook v3-pro), lalu panggil `model.load_weights("deeplarning/best_cocoa_weights.h5")`. Ukuran masukan adalah 224×224.

**Demo klasifikasi (Gradio):**

```bash
cd deeplarning
python app.py
```

**Deteksi YOLOv8:**

```bash
cd deeplarning
python train_yolo.py     # opsional: latih ulang (konversi COCO -> YOLO terlebih dahulu)
python realtime_cam.py   # deteksi webcam dengan runs_cocoa/yolov8n_cocoa_realtime/weights/best.pt
```

Untuk memakai hasil pelatihan YOLO yang sudah dikemas, ekstrak `runs_cocoa/yolov8n_cocoa_realtime.zip` atau gunakan `weights/best.pt` secara langsung:

```python
from ultralytics import YOLO
model = YOLO("deeplarning/runs_cocoa/yolov8n_cocoa_realtime/weights/best.pt")
results = model("image.jpg")
```

## Anggota Kelompok 12

| No. | Nama | NIM |
| --- | --- | --- |
| 1 | Kenzie Viorel Sormin | 2902557933 |
| 2 | Gilbert Alpharo Keliat | 2902592330 |
| 3 | Billie Fernanda | 2902586630 |
| 4 | Jonathan Salim | 2902595591 |

## Ucapan Terima Kasih

Dataset: Cocoa Beans v1 melalui [Roboflow](https://roboflow.com). Deteksi: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
