#!/usr/bin/env python3
"""
Train YOLO11s on the 25-class Rust dataset using local RTX 4060 GPU,
export per-class evaluation metrics, and render a short live inference demo clip.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "dataset_25class" / "data.yaml"
RUNS_DIR = BASE_DIR / "runs"
DEFAULT_DEMO_VIDEO = Path("videos") / "sample.mkv"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLO11s on 25-class Rust dataset.")
    parser.add_argument("--model", default="yolo11s.pt", help="Pretrained YOLO model (default: yolo11s.pt).")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", default="rust25_v1")
    parser.add_argument("--skip-demo", action="store_true")
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Training {args.model} on device={device} ({gpu_name})")
    print(f"Dataset: {DATA_YAML} | epochs={args.epochs} | imgsz={args.imgsz} | batch={args.batch}\n", flush=True)

    model = YOLO(args.model)
    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
        patience=25,
        cos_lr=True,
        amp=True,
        plots=True,
        save=True,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    print(f"\nBest weights saved to: {best_pt}", flush=True)

    # Detailed per-class validation report
    best_model = YOLO(str(best_pt))
    val_res = best_model.val(data=str(DATA_YAML), imgsz=args.imgsz, device=device, workers=args.workers)
    names = val_res.names
    box = val_res.box

    md = [
        f"# Rust 25-Class YOLO11s Validation Report (`{args.name}`)",
        "",
        f"- **Model:** `{args.model}` → `{best_pt}`",
        f"- **Overall mAP50:** `{box.map50:.4f}`",
        f"- **Overall mAP50-95:** `{box.map:.4f}`",
        f"- **Precision:** `{box.mp:.4f}` | **Recall:** `{box.mr:.4f}`",
        "",
        "## Per-Class Performance",
        "| ID | Class | AP50 | AP50-95 |",
        "|---:|---|---:|---:|",
    ]
    rows = []
    for idx, cls_idx in enumerate(box.ap_class_index):
        cid = int(cls_idx)
        rows.append((cid, names[cid], float(box.ap50[idx]), float(box.ap[idx])))
    rows.sort(key=lambda r: -r[2])
    for cid, cname, ap50, ap in rows:
        md.append(f"| {cid} | `{cname}` | {ap50:.3f} | {ap:.3f} |")

    report_path = save_dir / "eval_report.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nEvaluation report saved to: {report_path}")
    print("\n".join(md[:12]))

    # Render a 12-second live inference demo clip from a real Rust recording
    if not args.skip_demo and DEFAULT_DEMO_VIDEO.exists():
        raw_clip = save_dir / "demo_input.mp4"
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", "00:07:55", "-t", "12",
            "-i", str(DEFAULT_DEMO_VIDEO),
            "-vf", "scale=1280:720",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-an",
            str(raw_clip),
        ]
        try:
            subprocess.check_call(cmd)
            print(f"\nRunning live inference on 12s Rust clip: {raw_clip}", flush=True)
            best_model.predict(
                source=str(raw_clip),
                imgsz=args.imgsz,
                conf=0.25,
                device=device,
                save=True,
                project=str(save_dir),
                name="demo_pred",
                exist_ok=True,
                verbose=False,
            )
            print(f"Demo inference video saved under: {save_dir / 'demo_pred'}")
        except Exception as exc:
            print(f"[!] Demo clip skipped: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
