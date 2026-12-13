#!/usr/bin/env python3
"""
OpenRouter Free Vision Models Benchmark for Rust YOLO Auto-Labeling.
Sends test screenshots to each free vision model, requests compact JSON
bounding boxes, draws annotations onto the original images, exports YOLO .txt
labels, and writes a side-by-side summary report.
"""

from __future__ import annotations

import argparse
import base64
import colorsys
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
CLASSES_FILE = BASE_DIR / "classes.json"
IMAGES_DIR = BASE_DIR / "images"
OUTPUTS_DIR = BASE_DIR / "outputs"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

FREE_MODELS = [
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_api_key() -> str:
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "OPENROUTER_API_KEY":
                return v.strip().strip('"').strip("'")
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError(f"OPENROUTER_API_KEY not found in {ENV_FILE} or environment.")
    return key


def load_classes() -> tuple[list[dict[str, Any]], dict[int, str], dict[str, int]]:
    classes = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))
    id_to_name = {int(c["id"]): str(c["name"]) for c in classes}
    name_to_id = {str(c["name"]).lower(): int(c["id"]) for c in classes}
    return classes, id_to_name, name_to_id


def build_prompt(classes: list[dict[str, Any]]) -> str:
    class_lines = "\n".join(
        f'  {c["id"]}: {c["name"]} ({c["desc"]})' for c in classes
    )
    return (
        "You are an expert computer-vision annotator for screenshots from the survival video game Rust.\n"
        "Detect EVERY clearly visible world object in the image matching the classes below.\n\n"
        "STRICT RULES:\n"
        "1. Do NOT label HUD/UI overlays (health/hunger/thirst bars, hotbar icons, compass, FPS/ping text, chat, crosshair).\n"
        "2. Small rusty 1x1 or 2x1 sheet-metal/stone player bases in the distance are class 14 (building_exterior), NOT loot_crate.\n"
        "3. Plain snow grass, dead twigs, or generic ground foliage are NOT class 12 (hemp).\n"
        "4. Label each distinct rock, tree, building, crate, or barrel with its OWN tight bounding box — do NOT merge separate objects into one giant box.\n"
        "5. If an inventory/map/craft menu fully covers the screen and no world objects are visible, return [].\n\n"
        "Classes (id: name):\n"
        f"{class_lines}\n\n"
        "Return ONLY a valid JSON array (no markdown, no explanation, no extra text).\n"
        "Each element MUST be an object with integer keys:\n"
        '  {"c": <class_id>, "x1": <left 0-1000>, "y1": <top 0-1000>, "x2": <right 0-1000>, "y2": <bottom 0-1000>}\n\n'
        "Coordinate rules:\n"
        "- Coordinates are normalized integers from 0 to 1000 relative to image width (x) and height (y).\n"
        "- x1 < x2 and y1 < y2.\n"
        "- Make boxes tight around each object. Include both foreground and clearly visible mid/background objects.\n"
        "- If nothing matches, return [].\n"
    )


def encode_image_resized(image_path: Path, max_dim: int = 1280, quality: int = 85) -> tuple[str, tuple[int, int]]:
    with Image.open(image_path) as img:
        orig_size = img.size
        rgb = img.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", orig_size


def extract_point_boxes(raw_text: str) -> list[dict[str, Any]]:
    """Parse Perceptron native <collection>/<point_box> XML format."""
    if "<point_box" not in raw_text:
        return []
    items: list[dict[str, Any]] = []
    # Match collections first
    used_spans: list[tuple[int, int]] = []
    for col in re.finditer(
        r'<collection[^>]*mention="([^"]+)"[^>]*>([\s\S]*?)</collection>',
        raw_text,
        re.IGNORECASE,
    ):
        col_label = col.group(1).strip()
        used_spans.append(col.span())
        for pb in re.finditer(
            r'<point_box(?:[^>]*mention="([^"]+)")?[^>]*>\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)\s*</point_box>',
            col.group(2),
            re.IGNORECASE,
        ):
            label = (pb.group(1) or col_label).strip()
            items.append(
                {
                    "c": label,
                    "x1": float(pb.group(2)),
                    "y1": float(pb.group(3)),
                    "x2": float(pb.group(4)),
                    "y2": float(pb.group(5)),
                }
            )
    # Match standalone <point_box> outside collections
    for pb in re.finditer(
        r'<point_box[^>]*mention="([^"]+)"[^>]*>\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)\s*</point_box>',
        raw_text,
        re.IGNORECASE,
    ):
        if any(s <= pb.start() < e for s, e in used_spans):
            continue
        items.append(
            {
                "c": pb.group(1).strip(),
                "x1": float(pb.group(2)),
                "y1": float(pb.group(3)),
                "x2": float(pb.group(4)),
                "y2": float(pb.group(5)),
            }
        )
    return items


def extract_json_array(raw_text: str) -> list[Any]:
    text = (raw_text or "").strip()
    if not text:
        return []

    pb_items = extract_point_boxes(text)
    if pb_items:
        return pb_items

    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    # Try direct parse
    for candidate in [text]:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                for k in ("detections", "objects", "boxes", "items", "annotations"):
                    if isinstance(parsed.get(k), list):
                        return parsed[k]
        except json.JSONDecodeError:
            pass

    # Fallback: locate first [...] array in text
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            # Salvage individual JSON objects if truncated
            objs = re.findall(r"\{[^{}]+\}", snippet)
            recovered = []
            for o in objs:
                try:
                    recovered.append(json.loads(o))
                except json.JSONDecodeError:
                    continue
            if recovered:
                return recovered
    raise ValueError(f"Could not parse JSON array from response: {text[:300]}")


def normalize_detections(
    raw_items: list[Any],
    id_to_name: dict[int, str],
    name_to_id: dict[str, int],
) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue

        # Resolve class id
        c_raw = item.get("c", item.get("class_id", item.get("class", item.get("label"))))
        class_id: int | None = None
        if isinstance(c_raw, int) and c_raw in id_to_name:
            class_id = c_raw
        elif isinstance(c_raw, str):
            c_str = c_raw.strip().lower()
            if c_str.isdigit() and int(c_str) in id_to_name:
                class_id = int(c_str)
            elif c_str in name_to_id:
                class_id = name_to_id[c_str]
        if class_id is None:
            continue

        # Resolve coordinates (prefer explicit x1,y1,x2,y2; fallback to box arrays)
        coords = None
        if all(k in item for k in ("x1", "y1", "x2", "y2")):
            coords = (item["x1"], item["y1"], item["x2"], item["y2"])
        elif "b" in item and isinstance(item["b"], list) and len(item["b"]) == 4:
            coords = tuple(item["b"])
        elif "bbox" in item and isinstance(item["bbox"], list) and len(item["bbox"]) == 4:
            coords = tuple(item["bbox"])
        elif "box_2d" in item and isinstance(item["box_2d"], list) and len(item["box_2d"]) == 4:
            # Gemini box_2d convention is [ymin, xmin, ymax, xmax]
            y1, x1, y2, x2 = item["box_2d"]
            coords = (x1, y1, x2, y2)

        if coords is None:
            continue

        try:
            x1, y1, x2, y2 = [float(v) for v in coords]
        except (TypeError, ValueError):
            continue

        # Auto-detect 0..1 normalized coords vs 0..1000
        if max(x1, y1, x2, y2) <= 1.0:
            x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0

        # Clamp and order
        x1 = max(0.0, min(1000.0, x1))
        y1 = max(0.0, min(1000.0, y1))
        x2 = max(0.0, min(1000.0, x2))
        y2 = max(0.0, min(1000.0, y2))
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        # Skip degenerate boxes (< 0.3% width or height)
        if (x2 - x1) < 3.0 or (y2 - y1) < 3.0:
            continue

        detections.append(
            {
                "class_id": class_id,
                "class_name": id_to_name[class_id],
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
            }
        )
    return detections


def class_color(class_id: int) -> tuple[int, int, int]:
    hue = (class_id * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


def draw_annotations(image_path: Path, detections: list[dict[str, Any]], out_path: Path) -> None:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        draw = ImageDraw.Draw(rgb)
        font = ImageFont.load_default()
        line_w = max(2, int(round(min(w, h) / 450)))

        for det in detections:
            x1 = det["x1"] / 1000.0 * w
            y1 = det["y1"] / 1000.0 * h
            x2 = det["x2"] / 1000.0 * w
            y2 = det["y2"] / 1000.0 * h
            color = class_color(det["class_id"])

            draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

            label = f'{det["class_id"]}:{det["class_name"]}'
            tb = draw.textbbox((0, 0), label, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(0.0, y1 - th - 4)
            draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 4], fill=color)
            draw.text((x1 + 3, ty + 2), label, fill=(0, 0, 0), font=font)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(out_path, format="JPEG", quality=92)


def write_yolo_txt(detections: list[dict[str, Any]], out_path: Path) -> None:
    lines = []
    for det in detections:
        x1, y1, x2, y2 = det["x1"] / 1000.0, det["y1"] / 1000.0, det["x2"] / 1000.0, det["y2"] / 1000.0
        xc = (x1 + x2) / 2.0
        yc = (y1 + y2) / 2.0
        bw = x2 - x1
        bh = y2 - y1
        lines.append(f'{det["class_id"]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def call_openrouter(
    api_key: str,
    model: str,
    prompt: str,
    image_data_url: str,
    reasoning_effort: str = "low",
    structured: bool = False,
    timeout: int = 60,
    retries: int = 2,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost/rust-yolo-benchmark",
        "X-Title": "Rust YOLO Auto-Label Benchmark",
    }
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 8192,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
    }
    if reasoning_effort and reasoning_effort.lower() != "off":
        payload["reasoning"] = {"effort": reasoning_effort}
    if structured:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "detections",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "objects": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "c": {"type": "integer"},
                                    "x1": {"type": "integer"},
                                    "y1": {"type": "integer"},
                                    "x2": {"type": "integer"},
                                    "y2": {"type": "integer"},
                                },
                                "required": ["c", "x1", "y1", "x2", "y2"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["objects"],
                    "additionalProperties": False,
                },
            },
        }

    last_err = ""
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=timeout)
            elapsed = time.perf_counter() - t0
            if resp.status_code == 429 and attempt < retries:
                wait = 4 * (attempt + 1)
                print(f"    [429 rate-limit] waiting {wait}s and retrying...")
                time.sleep(wait)
                continue
            data = resp.json()
            if resp.status_code >= 400 or "error" in data:
                err_msg = data.get("error", {}).get("message", resp.text[:300])
                return {"ok": False, "status": resp.status_code, "elapsed": elapsed, "error": err_msg}
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning") or ""
            usage = data.get("usage") or {}
            return {
                "ok": True,
                "status": resp.status_code,
                "elapsed": elapsed,
                "content": content,
                "reasoning": reasoning,
                "usage": usage,
                "cost": usage.get("cost", 0.0),
            }
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            last_err = str(exc)
            if attempt < retries:
                time.sleep(3)
                continue
            return {"ok": False, "status": 0, "elapsed": elapsed, "error": last_err}
    return {"ok": False, "status": 0, "elapsed": 0.0, "error": last_err}


def slugify_model(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model)


def collect_images(image_arg: str | None) -> list[Path]:
    if image_arg:
        p = Path(image_arg)
        if not p.is_absolute() and not p.exists():
            p = (BASE_DIR / p).resolve()
        else:
            p = p.resolve()
        if p.is_file():
            return [p]
        if p.is_dir():
            return sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        raise FileNotFoundError(f"Image path not found: {p}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(f for f in IMAGES_DIR.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark free OpenRouter vision models for Rust YOLO labeling.")
    parser.add_argument("--model", help="Run only a single model ID (exact OpenRouter ID).")
    parser.add_argument("--image", help="Path to a single image or folder (default: test/images/).")
    parser.add_argument("--max-dim", type=int, default=1280, help="Resize longest side before sending (default: 1280).")
    parser.add_argument("--reasoning", default="low", help="Reasoning effort: off, none, minimal, low, medium, high (default: low).")
    parser.add_argument("--structured", action="store_true", help="Enforce JSON schema output (prevents missing keys).")
    parser.add_argument("--list-models", action="store_true", help="Print configured free models and exit.")
    args = parser.parse_args()

    if args.list_models:
        print("Configured free vision models:")
        for i, m in enumerate(FREE_MODELS, 1):
            print(f"  {i}. {m}")
        return 0

    api_key = load_api_key()
    classes, id_to_name, name_to_id = load_classes()
    prompt = build_prompt(classes)
    images = collect_images(args.image)

    if not images:
        print(f"[!] No test images found in: {IMAGES_DIR}")
        print("    Drop 1-3 Rust screenshots (.png/.jpg) into test/images/ and run again.")
        return 1

    models = [args.model] if args.model else FREE_MODELS
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Also write YOLO classes.txt for easy import into LabelImg / Roboflow / YOLO
    (OUTPUTS_DIR / "classes.txt").write_text(
        "\n".join(c["name"] for c in sorted(classes, key=lambda x: x["id"])) + "\n",
        encoding="utf-8",
    )

    summary_rows: list[dict[str, Any]] = []

    for img_path in images:
        print(f"\n=== Image: {img_path.name} ===")
        data_url, orig_size = encode_image_resized(img_path, max_dim=args.max_dim)
        print(f"Original size: {orig_size[0]}x{orig_size[1]} (sent max_dim={args.max_dim})")

        for model in models:
            print(f"  -> Testing {model} ...", flush=True)
            res = call_openrouter(api_key, model, prompt, data_url, reasoning_effort=args.reasoning, structured=args.structured)
            model_dir = OUTPUTS_DIR / slugify_model(model)
            model_dir.mkdir(parents=True, exist_ok=True)

            row: dict[str, Any] = {
                "image": img_path.name,
                "model": model,
                "ok": False,
                "elapsed_s": round(res.get("elapsed", 0.0), 2),
                "detections": 0,
                "prompt_tokens": res.get("usage", {}).get("prompt_tokens", 0) if res.get("ok") else 0,
                "completion_tokens": res.get("usage", {}).get("completion_tokens", 0) if res.get("ok") else 0,
                "cost_usd": res.get("cost", 0.0) if res.get("ok") else 0.0,
                "error": "",
            }

            if not res.get("ok"):
                row["error"] = res.get("error", "Unknown error")
                print(f"     [FAIL] {row['elapsed_s']}s | {row['error'][:120]}")
                (model_dir / f"{img_path.stem}_error.json").write_text(
                    json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                summary_rows.append(row)
                continue

            raw_content = res["content"]
            try:
                raw_items = extract_json_array(raw_content)
                dets = normalize_detections(raw_items, id_to_name, name_to_id)
                row["ok"] = True
                row["detections"] = len(dets)

                # Save JSON, YOLO txt, and annotated image
                out_json = model_dir / f"{img_path.stem}.json"
                out_txt = model_dir / f"{img_path.stem}.txt"
                out_jpg = model_dir / f"{img_path.stem}_annotated.jpg"

                out_json.write_text(
                    json.dumps(
                        {
                            "model": model,
                            "image": img_path.name,
                            "orig_size": list(orig_size),
                            "elapsed_s": row["elapsed_s"],
                            "usage": res.get("usage", {}),
                            "detections": dets,
                            "raw_content": raw_content,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                write_yolo_txt(dets, out_txt)
                draw_annotations(img_path, dets, out_jpg)

                class_counts: dict[str, int] = {}
                for d in dets:
                    class_counts[d["class_name"]] = class_counts.get(d["class_name"], 0) + 1
                top_classes = ", ".join(f"{k}:{v}" for k, v in sorted(class_counts.items(), key=lambda kv: -kv[1])[:6])
                print(
                    f"     [OK] {row['elapsed_s']}s | {len(dets)} boxes | "
                    f"tokens {row['prompt_tokens']}/{row['completion_tokens']} | {top_classes}"
                )
            except Exception as exc:
                row["error"] = str(exc)
                print(f"     [PARSE ERR] {row['elapsed_s']}s | {row['error'][:120]}")
                (model_dir / f"{img_path.stem}_raw.txt").write_text(raw_content, encoding="utf-8")

            summary_rows.append(row)
            time.sleep(1.5)  # Gentle pause between free-tier requests

    # Write markdown + json summary
    summary_json = OUTPUTS_DIR / "summary.json"
    summary_json.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# OpenRouter Free Vision Models Benchmark",
        "",
        "| Image | Model | Status | Time (s) | Boxes | Tokens (in/out) | Cost ($) | Note |",
        "|---|---|---|---:|---:|---|---:|---|",
    ]
    for r in summary_rows:
        status = "OK" if r["ok"] else "ERR"
        note = r["error"].replace("|", "/")[:80] if r["error"] else ""
        md_lines.append(
            f"| {r['image']} | `{r['model']}` | {status} | {r['elapsed_s']} | {r['detections']} | "
            f"{r['prompt_tokens']}/{r['completion_tokens']} | {r['cost_usd']:.5f} | {note} |"
        )
    summary_md = OUTPUTS_DIR / "summary.md"
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nDone! Summary written to: {summary_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
