#!/usr/bin/env python3
"""
Fair Head-to-Head Benchmark on Local RTX 4060:
  YOLO11s v3 (best.pt)  vs  RF-DETR-Small (checkpoint_best_total.pth)

1. Same 377 validation images -> evaluated with the EXACT same official pycocotools COCOeval.
2. Per-class AP50 breakdown for all 25 Rust classes.
3. Real RTX 4060 end-to-end latency & FPS (10 warmup + 100 timed frames).
4. Side-by-side 12-second Rust comparison video (Left: YOLO11s v3 | Right: RF-DETR-Small).
"""

from __future__ import annotations

import colorsys
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from rfdetr import RFDETRSmall
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
COCO_VAL_DIR = BASE_DIR / "dataset_25class_coco" / "valid"
COCO_VAL_JSON = COCO_VAL_DIR / "_annotations.coco.json"
YOLO_WEIGHTS = BASE_DIR / "runs" / "rust25_v3" / "weights" / "best.pt"
RFDETR_WEIGHTS = BASE_DIR / "runs" / "rfdetr_small_v1" / "checkpoint_best_total.pth"
DEMO_INPUT = BASE_DIR / "runs" / "rust25_v3" / "demo_input.mp4"
OUT_DIR = BASE_DIR / "runs" / "compare_yolo_vs_rfdetr"


def class_color_bgr(cid: int) -> tuple[int, int, int]:
    hue = (cid * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def draw_boxes_bgr(
    frame_bgr: np.ndarray,
    xyxy: np.ndarray,
    class_ids: np.ndarray,
    confs: np.ndarray,
    id_to_name: dict[int, str],
    header_text: str,
) -> np.ndarray:
    vis = frame_bgr.copy()
    for box, cid, conf in zip(xyxy, class_ids, confs):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cid_i = int(cid)
        color = class_color_bgr(cid_i)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{id_to_name.get(cid_i, str(cid_i))} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(vis, label, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    # Top banner
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (18, 18, 18), -1)
    cv2.putText(vis, header_text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def run_coco_eval(coco_gt: COCO, dt_records: list[dict], id_to_name: dict[int, str]) -> dict:
    if not dt_records:
        return {"map50": 0.0, "map50_95": 0.0, "ar100": 0.0, "per_class_ap50": {}}

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dt_records)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    map50_95 = float(ev.stats[0])
    map50 = float(ev.stats[1])
    ar100 = float(ev.stats[8])

    # Per-class AP50: precision shape is [T, R, K, A, M]; T=0 is IoU=0.50, A=0 is all, M=2 is maxDet=100
    precisions = ev.eval["precision"]
    per_class: dict[str, float] = {}
    cat_ids = ev.params.catIds
    for k_idx, cid in enumerate(cat_ids):
        p = precisions[0, :, k_idx, 0, 2]
        valid = p[p > -1]
        ap50 = float(np.mean(valid)) if valid.size > 0 else 0.0
        per_class[id_to_name[int(cid)]] = ap50

    return {
        "map50": map50,
        "map50_95": map50_95,
        "ar100": ar100,
        "per_class_ap50": per_class,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Benchmarking on GPU: {gpu_name}", flush=True)

    coco_gt = COCO(str(COCO_VAL_JSON))
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    id_to_name = {int(c["id"]): c["name"] for c in cats}
    img_infos = coco_gt.loadImgs(coco_gt.getImgIds())
    print(f"Validation set: {len(img_infos)} images, {len(coco_gt.anns)} ground-truth boxes, {len(cats)} classes\n", flush=True)

    # Load both models on RTX 4060
    print("Loading YOLO11s v3...", flush=True)
    yolo = YOLO(str(YOLO_WEIGHTS))

    print("Loading RF-DETR-Small...", flush=True)
    rfdetr = RFDETRSmall(pretrain_weights=str(RFDETR_WEIGHTS))
    try:
        rfdetr.optimize_for_inference()
        print("RF-DETR optimize_for_inference() enabled!", flush=True)
    except Exception as exc:
        print(f"RF-DETR optimize_for_inference skipped ({exc}), using eager CUDA.", flush=True)

    # Preload PIL/numpy images for fair timing (first 110 frames for FPS benchmark)
    print("\n--- Phase 1: Real RTX 4060 Speed Test (10 warmup + 100 timed frames) ---", flush=True)
    bench_paths = [COCO_VAL_DIR / info["file_name"] for info in img_infos[:110]]
    bench_bgr = [cv2.imread(str(p)) for p in bench_paths]
    bench_pil = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in bench_bgr]

    # Warmup YOLO
    for im in bench_bgr[:10]:
        yolo.predict(im, imgsz=800, conf=0.05, device=0, half=True, verbose=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for im in bench_bgr[10:110]:
        yolo.predict(im, imgsz=800, conf=0.05, device=0, half=True, verbose=False)
    torch.cuda.synchronize()
    yolo_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    yolo_fps = 1000.0 / yolo_ms
    print(f"YOLO11s v3 (800px FP16):    {yolo_ms:6.2f} ms/frame  ({yolo_fps:6.1f} FPS)", flush=True)

    # Warmup RF-DETR
    for im in bench_pil[:10]:
        rfdetr.predict(im, threshold=0.05)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for im in bench_pil[10:110]:
        rfdetr.predict(im, threshold=0.05)
    torch.cuda.synchronize()
    rf_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    rf_fps = 1000.0 / rf_ms
    print(f"RF-DETR-Small (512px CUDA): {rf_ms:6.2f} ms/frame  ({rf_fps:6.1f} FPS)", flush=True)

    # Phase 2: Full 377-image identical COCOeval
    print("\n--- Phase 2: Identical 377-Image COCOeval (mAP50 & mAP50-95) ---", flush=True)
    yolo_dts: list[dict] = []
    rf_dts: list[dict] = []

    for idx, info in enumerate(img_infos, 1):
        img_id = int(info["id"])
        p = COCO_VAL_DIR / info["file_name"]
        im_bgr = cv2.imread(str(p))
        im_pil = Image.fromarray(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB))

        # YOLO prediction (low conf=0.001 for accurate PR curve)
        yr = yolo.predict(im_bgr, imgsz=800, conf=0.001, device=0, half=True, verbose=False)[0]
        if len(yr.boxes) > 0:
            xyxy = yr.boxes.xyxy.cpu().numpy()
            confs = yr.boxes.conf.cpu().numpy()
            clss = yr.boxes.cls.cpu().numpy()
            for (x1, y1, x2, y2), cf, cid in zip(xyxy, confs, clss):
                yolo_dts.append({
                    "image_id": img_id,
                    "category_id": int(cid),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(cf),
                })

        # RF-DETR prediction (low threshold=0.001 for accurate PR curve)
        rd = rfdetr.predict(im_pil, threshold=0.001)
        if len(rd.xyxy) > 0:
            for (x1, y1, x2, y2), cf, cid in zip(rd.xyxy, rd.confidence, rd.class_id):
                rf_dts.append({
                    "image_id": img_id,
                    "category_id": int(cid),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(cf),
                })

        if idx % 100 == 0 or idx == len(img_infos):
            print(f"  Evaluated {idx}/{len(img_infos)} validation images...", flush=True)

    yolo_res = run_coco_eval(coco_gt, yolo_dts, id_to_name)
    rf_res = run_coco_eval(coco_gt, rf_dts, id_to_name)

    print("\n=== OFFICIAL COCOeval RESULTS (IDENTICAL 377 VAL IMAGES) ===")
    print(f"YOLO11s v3    | mAP50={yolo_res['map50']:.4f} | mAP50-95={yolo_res['map50_95']:.4f} | AR100={yolo_res['ar100']:.4f} | {yolo_fps:.1f} FPS ({yolo_ms:.2f} ms)")
    print(f"RF-DETR-Small | mAP50={rf_res['map50']:.4f} | mAP50-95={rf_res['map50_95']:.4f} | AR100={rf_res['ar100']:.4f} | {rf_fps:.1f} FPS ({rf_ms:.2f} ms)")

    # Write markdown report
    md = [
        "# Head-to-Head Benchmark: YOLO11s v3 vs RF-DETR-Small (RTX 4060)",
        "",
        f"- **GPU:** `{gpu_name}`",
        f"- **Test Set:** Identical **{len(img_infos)}** validation images (**{len(coco_gt.anns)}** boxes, 25 Rust classes) via `pycocotools.COCOeval`",
        "",
        "## Overall Summary",
        "| Model | Size | Latency (ms) | **Real FPS** | **COCO mAP50** | **COCO mAP50-95** | AR@100 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **YOLO11s v3** (800px FP16) | 18.4 MB | {yolo_ms:.2f} ms | **{yolo_fps:.1f} FPS** | {yolo_res['map50']:.4f} | {yolo_res['map50_95']:.4f} | {yolo_res['ar100']:.4f} |",
        f"| **RF-DETR-Small** (512px CUDA) | 121.9 MB | {rf_ms:.2f} ms | **{rf_fps:.1f} FPS** | **{rf_res['map50']:.4f}** | **{rf_res['map50_95']:.4f}** | **{rf_res['ar100']:.4f}** |",
        "",
        "## Per-Class AP50 Comparison (All 25 Classes)",
        "| Class | YOLO11s v3 AP50 | RF-DETR-Small AP50 | Diff (RF-DETR - YOLO) | Winner |",
        "|---|---:|---:|---:|---|",
    ]
    rf_wins = 0
    yolo_wins = 0
    for cid in sorted(id_to_name.keys()):
        cname = id_to_name[cid]
        ya = yolo_res["per_class_ap50"].get(cname, 0.0)
        ra = rf_res["per_class_ap50"].get(cname, 0.0)
        diff = ra - ya
        if diff > 0.005:
            win = "RF-DETR"
            rf_wins += 1
        elif diff < -0.005:
            win = "YOLO11s"
            yolo_wins += 1
        else:
            win = "Tie"
        md.append(f"| `{cname}` | {ya:.3f} | {ra:.3f} | {diff:+.3f} | {win} |")

    md.append("")
    md.append(f"**Class Wins:** RF-DETR-Small = **{rf_wins}** | YOLO11s v3 = **{yolo_wins}**")
    report_path = OUT_DIR / "comparison_report.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nReport written to: {report_path}", flush=True)

    # Phase 3: Side-by-side 12s Rust demo video
    if DEMO_INPUT.exists():
        print("\n--- Phase 3: Rendering Side-by-Side Comparison Video ---", flush=True)
        cap = cv2.VideoCapture(str(DEMO_INPUT))
        fps_vid = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Resize each half to 960x540 -> combined 1920x540 crisp 1080p-width split screen
        half_w, half_h = 960, 540
        out_vid = OUT_DIR / "yolo_vs_rfdetr_side_by_side.mp4"
        writer = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps_vid, (half_w * 2, half_h))

        frame_idx = 0
        sample_saved = False
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            # YOLO (conf=0.30)
            t_y0 = time.perf_counter()
            yr = yolo.predict(frame, imgsz=800, conf=0.30, device=0, half=True, verbose=False)[0]
            y_ms_cur = (time.perf_counter() - t_y0) * 1000.0
            y_xyxy = yr.boxes.xyxy.cpu().numpy() if len(yr.boxes) else np.empty((0, 4))
            y_cls = yr.boxes.cls.cpu().numpy() if len(yr.boxes) else np.empty((0,))
            y_conf = yr.boxes.conf.cpu().numpy() if len(yr.boxes) else np.empty((0,))

            # RF-DETR (threshold=0.30)
            pil_f = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t_r0 = time.perf_counter()
            rd = rfdetr.predict(pil_f, threshold=0.30)
            r_ms_cur = (time.perf_counter() - t_r0) * 1000.0

            left = draw_boxes_bgr(
                frame, y_xyxy, y_cls, y_conf, id_to_name,
                f"YOLO11s v3 | {len(y_xyxy)} boxes | {1000.0/max(0.1,y_ms_cur):.0f} FPS ({y_ms_cur:.1f}ms)"
            )
            right = draw_boxes_bgr(
                frame, rd.xyxy, rd.class_id, rd.confidence, id_to_name,
                f"RF-DETR-Small | {len(rd.xyxy)} boxes | {1000.0/max(0.1,r_ms_cur):.0f} FPS ({r_ms_cur:.1f}ms)"
            )

            left_r = cv2.resize(left, (half_w, half_h))
            right_r = cv2.resize(right, (half_w, half_h))
            combined = np.hstack([left_r, right_r])
            writer.write(combined)

            if not sample_saved and frame_idx == 150:
                cv2.imwrite(str(OUT_DIR / "side_by_side_frame.jpg"), combined, [cv2.IMWRITE_JPEG_QUALITY, 92])
                sample_saved = True

        cap.release()
        writer.release()
        print(f"Side-by-side video saved: {out_vid} ({frame_idx} frames)", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
