#!/usr/bin/env python3
"""
Batch Auto-Labeling Pipeline for Rust YOLO Dataset using OpenRouter.
- Resumable: skips images that already have a valid .json record in raw_json/.
- Parallel workers with rate-limit backoff & retries.
- Safe budget cap (--max-budget) and automatic stop on credit/daily-quota exhaustion.
- Outputs ready-to-train YOLO dataset structure (images/, labels/, annotated/, raw_json/, classes.txt, data.yaml).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
import test_models as tm  # noqa: E402

DATASET_DIR = BASE_DIR / "dataset"
DEFAULT_MODEL = "qwen/qwen3-vl-235b-a22b-instruct"


def build_rust_prompt(classes: list[dict[str, Any]]) -> str:
    class_lines = "\n".join(f'  {c["id"]}: {c["name"]} - {c["desc"]}' for c in classes)
    return (
        "You are an expert computer-vision annotator for screenshots from the survival video game Rust.\n"
        "Detect EVERY clearly visible world object in the image matching the classes below.\n\n"
        "STRICT RULES:\n"
        "1. Do NOT label HUD/UI overlays (health/hunger/thirst bars, hotbar icons, compass, FPS/ping text, chat, crosshair).\n"
        "2. Small rusty 1x1 or 2x1 sheet-metal/stone player bases in the distance are class 14 (building_exterior), NOT loot_crate.\n"
        "3. Plain snow grass, dead twigs, or generic ground foliage are NOT class 12 (hemp).\n"
        "4. Label each distinct rock, tree, building, crate, or barrel with its OWN tight bounding box — do NOT merge separate objects into one giant box.\n"
        "5. If an inventory/map/craft menu fully covers the screen and no world objects are visible, return [].\n\n"
        "Classes (id: name - description):\n"
        f"{class_lines}\n\n"
        "Output ONLY a valid JSON array (no markdown, no explanation, no extra text).\n"
        "Each object MUST have integer keys:\n"
        '  {"c": <class_id>, "x1": <left 0-1000>, "y1": <top 0-1000>, "x2": <right 0-1000>, "y2": <bottom 0-1000>}\n'
        "Coordinates are normalized 0..1000 (x1 < x2, y1 < y2).\n"
    )


def write_dataset_metadata(dataset_dir: Path, classes: list[dict[str, Any]]) -> None:
    ordered = sorted(classes, key=lambda c: int(c["id"]))
    (dataset_dir / "classes.txt").write_text(
        "\n".join(c["name"] for c in ordered) + "\n",
        encoding="utf-8",
    )
    yaml_lines = [
        f"path: {dataset_dir.as_posix()}",
        "train: images",
        "val: images",
        "",
        f"nc: {len(ordered)}",
        "names:",
    ]
    for c in ordered:
        yaml_lines.append(f'  {c["id"]}: {c["name"]}')
    (dataset_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch auto-label Rust images with OpenRouter.")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reasoning", default="low")
    parser.add_argument("--structured", action="store_true")
    parser.add_argument("--workers", type=int, default=3, help="Parallel requests (default: 3).")
    parser.add_argument("--max-dim", type=int, default=1280)
    parser.add_argument("--limit", type=int, default=0, help="Process at most N pending images (0 = all).")
    parser.add_argument("--max-budget", type=float, default=0.0, help="Stop cleanly once run cost reaches USD cap (0 = no cap).")
    parser.add_argument("--no-annotate", action="store_true", help="Skip saving annotated preview JPGs.")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    raw_dir = dataset_dir / "raw_json"
    ann_dir = dataset_dir / "annotated"
    for d in (labels_dir, raw_dir, ann_dir):
        d.mkdir(parents=True, exist_ok=True)

    api_key = tm.load_api_key()
    classes, id_to_name, name_to_id = tm.load_classes()
    write_dataset_metadata(dataset_dir, classes)
    prompt = build_rust_prompt(classes)

    all_images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in tm.IMAGE_EXTS
    )
    pending = [p for p in all_images if not (raw_dir / f"{p.stem}.json").exists()]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(
        f"Dataset:    {dataset_dir}\n"
        f"Model:      {args.model} (reasoning={args.reasoning}, structured={args.structured})\n"
        f"Images:     {len(all_images)} total | {len(all_images) - len(pending)} already done | {len(pending)} pending\n"
        f"Workers:    {args.workers} | Max Budget: ${args.max_budget:.3f}\n",
        flush=True,
    )
    if not pending:
        print("Nothing pending — all images are already labeled!")
        return 0

    lock = threading.Lock()
    stop_event = threading.Event()
    stats = {"done": 0, "ok": 0, "err": 0, "consec_err": 0, "boxes": 0, "cost": 0.0, "stop_reason": ""}
    t_start = time.perf_counter()

    def process_one(img_path: Path) -> None:
        if stop_event.is_set():
            return

        data_url, orig_size = tm.encode_image_resized(img_path, max_dim=args.max_dim)
        res = tm.call_openrouter(
            api_key=api_key,
            model=args.model,
            prompt=prompt,
            image_data_url=data_url,
            reasoning_effort=args.reasoning,
            structured=args.structured,
            timeout=90,
            retries=3,
        )

        ok = False
        dets: list[dict[str, Any]] = []
        err_msg = ""
        if res.get("ok"):
            try:
                raw_items = tm.extract_json_array(res["content"])
                dets = tm.normalize_detections(raw_items, id_to_name, name_to_id)
                ok = True
            except Exception as exc:
                err_msg = str(exc)
        else:
            err_msg = str(res.get("error", "API error"))

        if ok:
            tm.write_yolo_txt(dets, labels_dir / f"{img_path.stem}.txt")
            if not args.no_annotate:
                tm.draw_annotations(img_path, dets, ann_dir / f"{img_path.stem}.jpg")
            (raw_dir / f"{img_path.stem}.json").write_text(
                json.dumps(
                    {
                        "model": args.model,
                        "image": img_path.name,
                        "orig_size": list(orig_size),
                        "elapsed_s": round(res.get("elapsed", 0.0), 2),
                        "usage": res.get("usage", {}),
                        "detections": dets,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            # Clean any old error file if this was a retry
            old_err = raw_dir / f"{img_path.stem}_error.json"
            if old_err.exists():
                old_err.unlink()
        else:
            (raw_dir / f"{img_path.stem}_error.json").write_text(
                json.dumps({"image": img_path.name, "error": err_msg, "res": res}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        with lock:
            stats["done"] += 1
            if ok:
                stats["ok"] += 1
                stats["consec_err"] = 0
                stats["boxes"] += len(dets)
                stats["cost"] += float(res.get("cost") or 0.0)
            else:
                stats["err"] += 1
                stats["consec_err"] += 1
                status_code = res.get("status", 0)
                low_err = err_msg.lower()
                if status_code == 402 or "insufficient credits" in low_err or "key limit" in low_err or "free-models-per-day" in low_err:
                    stats["stop_reason"] = f"Quota/budget reached ({err_msg[:80]})"
                    stop_event.set()
                elif stats["consec_err"] >= 8:
                    stats["stop_reason"] = f"8 consecutive errors ({err_msg[:80]})"
                    stop_event.set()

            if args.max_budget > 0 and stats["cost"] >= args.max_budget:
                stats["stop_reason"] = f"Max budget ${args.max_budget:.3f} reached (${stats['cost']:.4f})"
                stop_event.set()

            elapsed_total = time.perf_counter() - t_start
            rate = stats["done"] / max(0.1, elapsed_total)
            eta_min = (len(pending) - stats["done"]) / max(0.01, rate) / 60.0
            status_tag = f"OK {len(dets):2d} boxes" if ok else f"ERR: {err_msg[:55]}"
            print(
                f"[{stats['done']:4d}/{len(pending):4d}] {img_path.name:24s} | "
                f"{res.get('elapsed', 0):5.1f}s | {status_tag} | "
                f"ETA {eta_min:4.1f}m | cost ${stats['cost']:.4f}",
                flush=True,
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, p) for p in pending]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    if stats["stop_reason"]:
        print(f"\n[STOPPED CLEANLY] {stats['stop_reason']}", flush=True)

    # Build combined dataset report across ALL labeled JSONs
    class_counts: dict[str, int] = {}
    model_counts: dict[str, int] = {}
    total_labeled = 0
    total_cost_all = 0.0
    for jf in raw_dir.glob("*.json"):
        if jf.name.endswith("_error.json"):
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        total_labeled += 1
        m = data.get("model", "unknown")
        model_counts[m] = model_counts.get(m, 0) + 1
        total_cost_all += float((data.get("usage") or {}).get("cost") or 0.0)
        for d in data.get("detections", []):
            cname = d["class_name"]
            class_counts[cname] = class_counts.get(cname, 0) + 1

    model_summary = ", ".join(f"`{m}`: {cnt}" for m, cnt in sorted(model_counts.items()))
    report_lines = [
        "# Rust YOLO Dataset Auto-Labeling Report",
        "",
        f"- **Models Used:** {model_summary}",
        f"- **Total Labeled Images:** {total_labeled} / {len(all_images)}",
        f"- **This Run:** +{stats['ok']} OK, {stats['err']} errors, ${stats['cost']:.5f}",
        f"- **Total Dataset Boxes:** {sum(class_counts.values())}",
        f"- **Cumulative Dataset API Cost:** ${total_cost_all:.5f}",
        "",
        "## Class Distribution",
        "| Class | Count |",
        "|---|---:|",
    ]
    for cname, cnt in sorted(class_counts.items(), key=lambda kv: -kv[1]):
        report_lines.append(f"| `{cname}` | {cnt} |")

    report_path = dataset_dir / "report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\nFinished! Total labeled={total_labeled}/{len(all_images)} | Run cost=${stats['cost']:.5f} | Report: {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
