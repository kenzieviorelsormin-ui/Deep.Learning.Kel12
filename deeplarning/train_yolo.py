import json
import os
import shutil
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COCO_DIR = os.path.join(BASE_DIR, "Cocoa Beans.v1i.coco")
YOLO_DIR = os.path.join(BASE_DIR, "cocoa_yolo_dataset")

def convert_coco_to_yolo():
    if not os.path.exists(COCO_DIR):
        raise FileNotFoundError(f"Folder dataset '{COCO_DIR}' tidak ditemukan!")

    splits = ["train", "valid", "test"]
    category_map = {}
    class_names = []

    for split in splits:
        src_split_dir = os.path.join(COCO_DIR, split)
        ann_file = os.path.join(src_split_dir, "_annotations.coco.json")
        if not os.path.exists(ann_file):
            continue

        with open(ann_file, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        # Bangun daftar kelas bersih (abaikan supercategory 'cocoa-beans' jika id=0 kosong)
        if not category_map:
            valid_cats = [c for c in coco_data["categories"] if c.get("supercategory") != "none"]
            if not valid_cats:
                valid_cats = coco_data["categories"]
            valid_cats.sort(key=lambda c: c["id"])
            for new_idx, cat in enumerate(valid_cats):
                category_map[cat["id"]] = new_idx
                class_names.append(cat["name"])

        img_dest_dir = os.path.join(YOLO_DIR, split, "images")
        lbl_dest_dir = os.path.join(YOLO_DIR, split, "labels")
        os.makedirs(img_dest_dir, exist_ok=True)
        os.makedirs(lbl_dest_dir, exist_ok=True)

        images_info = {img["id"]: img for img in coco_data["images"]}
        anns_by_img = {img_id: [] for img_id in images_info}
        for ann in coco_data["annotations"]:
            if ann["category_id"] in category_map and ann["image_id"] in anns_by_img:
                anns_by_img[ann["image_id"]].append(ann)

        for img_id, img_meta in images_info.items():
            file_name = img_meta["file_name"]
            src_img_path = os.path.join(src_split_dir, file_name)
            if not os.path.exists(src_img_path):
                continue

            shutil.copy2(src_img_path, os.path.join(img_dest_dir, file_name))

            W, H = img_meta["width"], img_meta["height"]
            base_name = os.path.splitext(file_name)[0]
            lbl_path = os.path.join(lbl_dest_dir, f"{base_name}.txt")

            lines = []
            for ann in anns_by_img[img_id]:
                cls_id = category_map[ann["category_id"]]
                bx, by, bw, bh = ann["bbox"]  # format COCO: [x_min, y_min, width, height]
                x_center = max(0.0, min(1.0, (bx + bw / 2.0) / W))
                y_center = max(0.0, min(1.0, (by + bh / 2.0) / H))
                w_norm = max(0.0, min(1.0, bw / W))
                h_norm = max(0.0, min(1.0, bh / H))
                lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

            with open(lbl_path, "w", encoding="utf-8") as lf:
                lf.write("\n".join(lines))

    # Buat file konfigurasi data.yaml untuk YOLOv8
    yaml_path = os.path.join(YOLO_DIR, "data.yaml")
    yaml_content = (
        f"path: {YOLO_DIR.replace(os.sep, '/')}\n"
        f"train: train/images\n"
        f"val: valid/images\n"
        f"test: test/images\n\n"
        f"nc: {len(class_names)}\n"
        f"names: {class_names}\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yf.write(yaml_content)

    print(f"[SUKSES] Dataset YOLO siap di: {YOLO_DIR}")
    print(f"[INFO] Kelas terdeteksi ({len(class_names)}): {class_names}")
    return yaml_path

if __name__ == "__main__":
    data_yaml = convert_coco_to_yolo()

    # Unduh bobot dasar YOLOv8n (Nano - super ringan & real-time) dan latih pada dataset kakao
    model = YOLO("yolov8n.pt")
    model.train(
        data=data_yaml,
        epochs=60,
        imgsz=640,
        batch=16,
        patience=15,
        project=os.path.join(BASE_DIR, "runs_cocoa"),
        name="yolov8n_cocoa_realtime",
        exist_ok=True
    )
    print("\n[SELESAI] Model terbaik tersimpan di: runs_cocoa/yolov8n_cocoa_realtime/weights/best.pt")