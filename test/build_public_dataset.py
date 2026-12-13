#!/usr/bin/env python3
"""
Create an anonymized, open-source-ready COCO dataset archive (`rust25_coco_public.zip`)
by irreversibly pixelating + blurring the bottom-left in-game chat & team-list HUD region
and stripping all JPEG metadata/comments, plus generating clean README preview figures.
"""

from __future__ import annotations

import concurrent.futures
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SRC_COCO = BASE_DIR / "dataset_25class_coco"
OUT_ZIP = BASE_DIR / "rust25_coco_public.zip"
DOCS_DIR = BASE_DIR.parent / "docs"

# Bottom-left team list + chat HUD region (normalized fractions of image width/height)
MASK_X_MAX = 0.25  # 0..480 px on 1920x1080
MASK_Y_MIN = 0.72  # 778..1080 px on 1920x1080


def anonymize_frame(bgr: np.ndarray) -> np.ndarray:
    """Irreversibly pixelate + blur the bottom-left team/chat HUD corner."""
    h, w = bgr.shape[:2]
    x1 = int(w * MASK_X_MAX)
    y0 = int(h * MASK_Y_MIN)
    out = bgr.copy()
    roi = out[y0:h, 0:x1]
    rh, rw = roi.shape[:2]
    # Step 1: Heavy downscale (irreversible text destruction) + upscale
    small = cv2.resize(roi, (max(1, rw // 18), max(1, rh // 18)), interpolation=cv2.INTER_AREA)
    pix = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
    # Step 2: Gaussian smoothing for clean appearance
    blurred = cv2.GaussianBlur(pix, (31, 31), 0)
    out[y0:h, 0:x1] = blurred
    return out


def encode_anonymized_jpg(path: Path) -> tuple[str, bytes]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    clean = anonymize_frame(bgr)
    ok, buf = cv2.imencode(".jpg", clean, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG: {path}")
    return path.name, buf.tobytes()


def main() -> int:
    assert SRC_COCO.exists(), f"Missing source COCO directory: {SRC_COCO}"
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    splits = [s for s in ("train", "valid", "test") if (SRC_COCO / s).exists()]
    total_imgs = 0

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
        for split in splits:
            sdir = SRC_COCO / split
            ann_path = sdir / "_annotations.coco.json"
            if ann_path.exists():
                coco = json.loads(ann_path.read_text(encoding="utf-8"))
                coco["info"] = {
                    "description": "RustVision-25 Open-Source Object Detection Dataset (Anonymized HUD)",
                    "version": "1.0",
                    "license": "Research / Non-Commercial Community Dataset",
                }
                zf.writestr(
                    f"{split}/_annotations.coco.json",
                    json.dumps(coco, ensure_ascii=False, indent=2),
                )

            jpgs = sorted(sdir.glob("*.jpg"))
            print(f"Anonymizing split '{split}': {len(jpgs)} images...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for fname, data in ex.map(encode_anonymized_jpg, jpgs):
                    zf.writestr(f"{split}/{fname}", data)
                    total_imgs += 1

    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"Done! Created {OUT_ZIP} ({size_mb:.1f} MB, {total_imgs} anonymized images).")

    # Save 1 anonymized sample frame to docs/ for visual verification
    sample_src = SRC_COCO / "train" / "v01_000m35s.jpg"
    if sample_src.exists():
        bgr = cv2.imread(str(sample_src))
        cv2.imwrite(str(DOCS_DIR / "sample_anonymized.jpg"), anonymize_frame(bgr), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print("Saved anonymized verification sample:", DOCS_DIR / "sample_anonymized.jpg")

    # Generate a 2x2 RF-DETR 896px detection demo grid on anonymized unseen validation frames
    ckpt_896 = BASE_DIR / "runs" / "rfdetr_small_896_v1" / "checkpoint_best_total.pth"
    classes_txt = BASE_DIR / "dataset_25class" / "classes.txt"
    if ckpt_896.exists() and classes_txt.exists():
        from PIL import Image
        from rfdetr import RFDETRSmall

        class_names = [l.strip() for l in classes_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
        det = RFDETRSmall(pretrain_weights=str(ckpt_896), resolution=896)
        val_jpgs = sorted((SRC_COCO / "valid").glob("mine_v1*.jpg"))
        picks = [val_jpgs[i] for i in [0, min(6, len(val_jpgs) - 1), min(14, len(val_jpgs) - 1), min(22, len(val_jpgs) - 1)]]
        tiles = []
        for jp in picks:
            bgr = anonymize_frame(cv2.imread(str(jp)))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sv_det = det.predict(Image.fromarray(rgb), threshold=0.42)
            for box, score, cid in zip(sv_det.xyxy, sv_det.confidence, sv_det.class_id):
                x1, y1, x2, y2 = [float(v) for v in box]
                cx, cy = int((x1 + x2) * 0.5), int((y1 + y2) * 0.5)
                cname = class_names[int(cid)] if int(cid) < len(class_names) else str(cid)
                color = (48, 59, 255) if cname == "player" else (10, 214, 255) if cname == "ore_node" else (89, 209, 48)
                cv2.circle(bgr, (cx, cy), 6, (10, 10, 10), -1, cv2.LINE_AA)
                cv2.circle(bgr, (cx, cy), 4, color, -1, cv2.LINE_AA)
                lbl = f"{cname} {int(round(float(score)*100))}%"
                cv2.putText(bgr, lbl, (cx + 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (10, 10, 10), 3, cv2.LINE_AA)
                cv2.putText(bgr, lbl, (cx + 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
            tiles.append(cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA))
        grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
        cv2.imwrite(str(DOCS_DIR / "rfdetr_896_preview.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print("Saved 2x2 detection preview:", DOCS_DIR / "rfdetr_896_preview.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
