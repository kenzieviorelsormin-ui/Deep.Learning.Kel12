# cocoaAI: Cocoa Bean Quality Classification & Detection

Deep Learning course project (Group 12), repository `Deep.Learning.Kel12`.

cocoaAI grades cocoa beans into five quality classes: **Bare, Broken, Good, Moldy, Slaty**. The project has two parts:

1. **Image classification.** Several CNNs are trained and compared: a custom CNN (v1 and tuned), MobileNetV2 (fine-tuned), DenseNet121 and EfficientNetB0. The best model, **DenseNet121**, reaches **94.2% test accuracy** with test-time augmentation (from `best_model_meta.json`). Grad-CAM samples are included for interpretability.
2. **Real-time detection.** A **YOLOv8n** model finds and grades beans in a webcam stream. On the validation set it reaches mAP50 ≈ 1.0 and mAP50-95 ≈ 0.96 after 60 epochs (`runs_cocoa/yolov8n_cocoa_realtime/results.csv`).

The dataset is "Cocoa Beans v1" from Roboflow, exported in COCO format.

## Repository structure

All project files live in the `deeplarning/` folder (the spelling matches the folder name in the repo).

```
deeplarning/
├── train_cocoa_beans_v1.ipynb        # Notebook v1: baseline CNN
├── train_cocoa_beans-v2.ipynb        # Notebook v2
├── train_cocoa_beans-v3-pro.ipynb    # Notebook v3: pro models (DenseNet121, EfficientNetB0, ...)
├── train_yolo.py                     # COCO -> YOLO conversion + YOLOv8n training
├── crop_coco.py                      # Crops COCO boxes into per-class folders (cocoa_cls/)
├── app.py                            # Gradio app: image classification (DenseNet121)
├── app_realtime_gradio.py            # Gradio app: real-time version
├── realtime_cam.py                   # Webcam detection with YOLOv8n
├── realtime_hybrid.py                # Hybrid real-time pipeline
├── class_names.json                  # Class labels
├── best_model_meta.json              # Best architecture + test accuracy
│
├── Cocoa Beans.v1i.coco/             # Raw dataset (Roboflow, COCO format): train / valid / test
├── cocoa_cls/                        # Cropped images per class for classification
├── cocoa_yolo_dataset/               # Dataset converted to YOLO format
│
├── best_cocoa_weights.h5             # Best model weights (DenseNet121)
├── densenet_pro_weights.h5           # DenseNet121 weights
├── efficientnet_pro_weights.h5       # EfficientNetB0 weights
├── efficientnet_pro.keras            # EfficientNetB0 model file
├── cocoa_model.keras                 # Saved Keras model
├── baseline_cnn*.keras               # Custom CNN baselines (v1, tuned)
├── yolov8n.pt                        # YOLOv8n pretrained base weights
├── runs_cocoa/
│   ├── yolov8n_cocoa_realtime/       # YOLO training run: weights/best.pt, curves, results.csv
│   └── yolov8n_cocoa_realtime.zip    # Zipped copy of the YOLO run
│
└── cm_*.png, progress_*.png, gradcam_samples.png   # Confusion matrices, training curves, Grad-CAM
```

## How to run

**Requirements:** Python 3.9+ with `tensorflow`, `h5py`, `numpy`, `scipy`, `pillow`, `matplotlib`, `scikit-learn`, `gradio`, `ultralytics` and `opencv-python`. Install with:

```bash
pip install tensorflow h5py numpy scipy pillow matplotlib scikit-learn gradio ultralytics opencv-python
```

**Notebooks.** Open `deeplarning/train_cocoa_beans-v3-pro.ipynb` (or v1/v2) in Jupyter or Google Colab and run the cells in order. Check the dataset paths in the first cells.

**Load a trained classifier:**

```python
import tensorflow as tf
model = tf.keras.models.load_model("deeplarning/cocoa_model.keras")
```

The `.h5` files hold weights only. Rebuild the matching architecture (see `app.py` and the v3-pro notebook), then call `model.load_weights("deeplarning/best_cocoa_weights.h5")`. Input size is 224×224.

**Classification demo (Gradio):**

```bash
cd deeplarning
python app.py
```

**YOLOv8 detection:**

```bash
cd deeplarning
python train_yolo.py     # optional: retrain (converts COCO -> YOLO first)
python realtime_cam.py   # webcam detection with runs_cocoa/yolov8n_cocoa_realtime/weights/best.pt
```

To use the packaged YOLO run, unzip `runs_cocoa/yolov8n_cocoa_realtime.zip` or use `weights/best.pt` directly:

```python
from ultralytics import YOLO
model = YOLO("deeplarning/runs_cocoa/yolov8n_cocoa_realtime/weights/best.pt")
results = model("image.jpg")
```

## Group 12 Members

| No. | Name | NIM |
|-----|------|-----|
| 1 | _TBD_ | _TBD_ |
| 2 | _TBD_ | _TBD_ |
| 3 | _TBD_ | _TBD_ |
| 4 | _TBD_ | _TBD_ |
| 5 | _TBD_ | _TBD_ |

## Acknowledgements

Dataset: Cocoa Beans v1 via [Roboflow](https://roboflow.com). Detection: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
