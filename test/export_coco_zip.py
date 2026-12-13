#!/usr/bin/env python3
"""
Convert test/dataset_25class (YOLO format) into RF-DETR native COCO format
(train/, valid/, test/ with _annotations.coco.json) and package into a single
private zip ready for Google Drive -> Colab Pro A100 training.
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
YOLO_DIR = BASE_DIR / "dataset_25class"
COCO_DIR = BASE_DIR / "dataset_25class_coco"
ZIP_PATH = BASE_DIR / "rust25_coco.zip"


def build_coco_split(split_src: str, split_dst: str, class_names: list[str]) -> tuple[int, int]:
    img_src_dir = YOLO_DIR / "images" / split_src
    lbl_src_dir = YOLO_DIR / "labels" / split_src
    dst_dir = COCO_DIR / split_dst
    dst_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": i, "name": name, "supercategory": "rust"}
        for i, name in enumerate(class_names)
    ]
    images_meta = []
    annotations = []
    ann_id = 1

    img_files = sorted(
        p for p in img_src_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    for img_id, img_path in enumerate(img_files, 1):
        with Image.open(img_path) as im:
            w, h = im.size
        shutil.copy2(img_path, dst_dir / img_path.name)
        images_meta.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": w,
                "height": h,
            }
        )

        lbl_path = lbl_src_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            xc, yc, bw, bh = [float(x) for x in parts[1:]]
            box_w = bw * w
            box_h = bh * h
            x_min = max(0.0, (xc - bw / 2.0) * w)
            y_min = max(0.0, (yc - bh / 2.0) * h)
            box_w = min(box_w, w - x_min)
            box_h = min(box_h, h - y_min)
            if box_w < 1.0 or box_h < 1.0:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": [round(x_min, 2), round(y_min, 2), round(box_w, 2), round(box_h, 2)],
                    "area": round(box_w * box_h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_json = {
        "info": {"description": "Private Rust 25-class Object Detection Dataset"},
        "licenses": [],
        "categories": categories,
        "images": images_meta,
        "annotations": annotations,
    }
    (dst_dir / "_annotations.coco.json").write_text(
        json.dumps(coco_json, ensure_ascii=False), encoding="utf-8"
    )
    return len(images_meta), len(annotations)


def main() -> int:
    class_names = [
        line.strip()
        for line in (YOLO_DIR / "classes.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if COCO_DIR.exists():
        shutil.rmtree(COCO_DIR)

    tr_img, tr_ann = build_coco_split("train", "train", class_names)
    va_img, va_ann = build_coco_split("val", "valid", class_names)
    # RF-DETR also expects a test/ folder alongside train/ and valid/
    te_img, te_ann = build_coco_split("val", "test", class_names)

    print(f"COCO export ready: train={tr_img} imgs ({tr_ann} boxes) | valid={va_img} imgs ({va_ann} boxes) | test={te_img} imgs")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    # Use ZIP_STORED for JPEGs (already compressed -> instant zip & instant unzip in Colab!)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(COCO_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(COCO_DIR).as_posix())

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Created zip: {ZIP_PATH} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
