import json
import os
from collections import Counter
from PIL import Image

RAW_DIR = "Cocoa Beans.v1i.coco"  # Sesuai nama folder hasil ekstrakmu
OUT_DIR = "cocoa_cls"             # Folder tujuan yang terpisah per kelas
PADDING = 8

for split in ["train", "valid", "test"]:
    split_path = os.path.join(RAW_DIR, split)
    json_path = os.path.join(split_path, "_annotations.coco.json")

    if not os.path.exists(json_path):
        continue

    with open(json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    categories = {cat["id"]: cat["name"] for cat in coco["categories"]}
    counts = Counter()

    for idx, ann in enumerate(coco["annotations"]):
        img_info = images[ann["image_id"]]
        class_name = categories[ann["category_id"]]
        img_file = os.path.join(split_path, img_info["file_name"])

        if not os.path.exists(img_file):
            continue

        with Image.open(img_file) as im:
            im = im.convert("RGB")
            w_img, h_img = im.size
            x, y, w, h = ann["bbox"]

            left = max(0, int(round(x - PADDING)))
            top = max(0, int(round(y - PADDING)))
            right = min(w_img, int(round(x + w + PADDING)))
            bottom = min(h_img, int(round(y + h + PADDING)))

            if right > left and bottom > top:
                cropped = im.crop((left, top, right, bottom))
                save_folder = os.path.join(OUT_DIR, split, class_name)
                os.makedirs(save_folder, exist_ok=True)
                cropped.save(os.path.join(save_folder, f"{idx}_{img_info['file_name']}"))
                counts[class_name] += 1

    print(f"[{split.upper()}] Jumlah gambar per kelas: {dict(counts)}")

print(f"\nSelesai! Folder '{OUT_DIR}' sudah siap dipakai untuk training.")