# RustVision: 140 FPS Native Rust RF-DETR + TensorRT 10 Object Detection Pipeline

[![Rust](https://img.shields.io/badge/Rust-Native%20DXGI%20%2B%20Direct2D-orange?logo=rust)](rust_overlay/)
[![TensorRT](https://img.shields.io/badge/TensorRT%2010-FP16%20225%20FPS-76B900?logo=nvidia)](rust_overlay/src/detector.rs)
[![RF-DETR](https://img.shields.io/badge/Model-RF--DETR--Small%20(512px%20%2F%20896px)-58a6ff)](test/train_rfdetr_small_colab.ipynb)
[![Cost](https://img.shields.io/badge/Total%20Training%20%2B%20Labeling%20Cost-%3C%242.00-00e5a0)](#auto-labeling-pipeline--cost-breakdown)
[![Release](https://img.shields.io/github/v/release/Tarkys666/rust-vision-rfdetr-tensorrt?label=ONNX%20Models&color=a371f7)](https://github.com/Tarkys666/rust-vision-rfdetr-tensorrt/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An open-source, end-to-end **real-time computer vision & game-AI perception pipeline** written in **Rust** and **Python**, demonstrating how to go from **raw gameplay videos → zero-manual-label dataset → 140 FPS TensorRT FP16 detector** on a consumer **NVIDIA RTX 4060 (8 GB)** for under **$2 total**.

### Highlights
- **7× Faster Real-Time Inference in Native Rust:** Migrated from Python `mss + PIL` (**20 FPS**) → Python `dxcam + OpenCV` (**50 FPS**) → Native Rust **DXGI Desktop Duplication + 2×2 Area-Averaged ImageNet LUT + ONNX Runtime TensorRT 10 FP16 + Direct2D** (**139.6 FPS end-to-end**, **225.0 FPS pure GPU**!).
- **RF-DETR-Small Crushes YOLO11s on Unseen Gameplay:** **`0.554 mAP@50`** (`896px`) and **`0.509 mAP@50`** (`512px`) vs YOLO11s **`0.366 mAP@50`** (`800px`) on strictly unseen zero-leakage test frames — catching **2.6× more distant players** (`0.538` vs `0.208`).
- **Zero-Manual-Label Auto-Labeling (`<$2` Total):** Active Learning + MobileNetV3 visual diversity mining (`test/smart_mine.py`) + structured JSON VLM auto-labeling (`test/batch_label.py`) across **25 balanced gameplay classes** (`28,127` boxes).
- **Minimalist Direct2D Visualizer:** Renders crisp anti-aliased center dots + class & confidence labels (no cluttering bounding boxes) with hardware VSync and global hotkeys (`F8`, `F6/F7`, `F9`).

> **Research & Fair-Play Disclaimer:**  
> This repository is built strictly for **computer vision research, offline gameplay video analysis, and local sandbox AI agent perception**. It is not affiliated with Facepunch Studios. **Do not** run screen overlays or AI agents on Easy Anti-Cheat (EAC) protected online servers; test exclusively on recorded gameplay footage (`.mkv`/`.mp4`) or private, non-EAC local servers.

---

## Visual Results: YOLO11s vs RF-DETR-Small (896px)

Notice the tiny distant **`player`** on the mountain ridge inside the scope — completely missed by `YOLO11s (800px)` on the left, cleanly detected by `RF-DETR-Small (896px)` on the right *(all preview frames have bottom-left HUD irreversibly anonymized)*:

![YOLO11s vs RF-DETR-Small Side-by-Side Comparison](docs/yolo_vs_rfdetr_visual.jpg)

### Multi-Biome Center-Dot Preview (`RF-DETR-Small 896×896`)

![RF-DETR-Small 896x896 2x2 Detection Grid](docs/rfdetr_896_preview.jpg)

---

## Performance & Accuracy Benchmarks (RTX 4060 8 GB)

![FPS and Zero-Leakage mAP Benchmark](docs/benchmark_fps_map.png)

### 1. Real-Time Pipeline Latency (`1440×1080` Capture → Preprocess → GPU)

| Pipeline Implementation | Pure GPU Latency | End-to-End Latency | **Real End-to-End FPS** | Speedup |
| --- | :---: | :---: | :---: | :---: |
| Python (`mss` + PIL + PyTorch FP16) | 6.35 ms | ~50.0 ms | **~20.0 FPS** | 1.0× |
| Rust (`DXGI + LUT` + ORT CUDA FP32 · `512px`) | 30.40 ms | 32.47 ms | **30.8 FPS** | 1.5× |
| **Rust (`DXGI + 2×2 Area-Avg` + TensorRT 10 FP16 · `896px`)** | **18.17 ms** | **24.81 ms** | **40.3 FPS** | 2.0× |
| Python (`dxcam` + OpenCV + PyTorch FP16 · `512px`) | 6.35 ms | ~20.0 ms | **~50.0 FPS** | 2.5× |
| **Rust (`DXGI + 2×2 Area-Avg` + TensorRT 10 FP16 · `512px`)** | **4.44 ms** | **7.16 ms** | **139.6 FPS** *(225 FPS GPU)* | **7.0×** |

### 2. Zero-Leakage Detection Accuracy (`pycocotools.COCOeval`)

![Per-Class AP50 Comparison](docs/per_class_comparison.png)

| Model | Resolution | **COCO mAP@50** | **COCO mAP@50-95** | `player` AP50 | `ore_node` AP50 | `turret_trap` AP50 | `lock` AP50 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO11s v3 | `800×800` | `0.366` | `0.220` | `0.208` | `0.293` | `0.333` | `0.752` |
| **RF-DETR-Small v1** | `512×512` | `0.509` | `0.352` | `0.452` | **`0.614`** | `0.500` | `0.141` |
| **RF-DETR-Small 896** | `896×896` | **`0.554`** | **`0.384`** | **`0.538`** | `0.600` | **`1.000`** | **`0.667`** |

---

## Auto-Labeling Pipeline & Cost Breakdown

Instead of spending weeks hand-labeling 28,000+ boxes, the entire training pipeline runs in 4 automated steps:

```text
Raw Gameplay Videos (.mkv)
   │
   ▼  1. test/smart_mine.py        (MobileNetV3 diversity + YOLO uncertainty + HUD filter)
Diverse High-Value Frames (2,699 frames)
   │
   ▼  2. test/batch_label.py       (OpenRouter VLM structured JSON [0..1000] bbox -> validated)
28,127 Bounding Boxes across 57 -> 25 Classes (test/prepare_yolo25.py)
   │
   ▼  3. Colab Pro Notebooks       (RF-DETR-Small 512px L4 -> 896px A100 warm-start fine-tune)
Exported ONNX Models (auto-detected input size)
   │
   ▼  4. rust_overlay/             (DXGI + 2x2 Area-Avg LUT + TensorRT 10 FP16 + Direct2D)
140 FPS Real-Time Visualizer
```

### Actual End-to-End Cost

| Stage | Details | Actual Cost |
| --- | --- | :---: |
| **VLM Auto-Labeling** | `2,699` frames / `28,127` boxes (free tier + low-cost API) | **~$0.82** |
| **RF-DETR-Small `512×512` Training** | Google Colab Pro L4 GPU (~30 min, ~2.5 CU) | **~$0.25** |
| **RF-DETR-Small `896×896` Fine-Tune** | Google Colab Pro A100 40 GB (23 min, ~5.6 CU) | **~$0.55** |
| **Total (Raw Videos → 140 FPS Detector)** | Zero manual bounding-box drawing | **< $2.00** |

> **VLM Licensing & Open-Source Note:**  
> Pre-exported ONNX weights (`rfdetr-small-512.onnx`, `rfdetr-small-896.onnx`) and `classes.txt` are available under [**Releases `v1.0.0`**](https://github.com/Tarkys666/rust-vision-rfdetr-tensorrt/releases/tag/v1.0.0) for non-commercial computer vision research and benchmarking. Raw gameplay image datasets are **not** bundled in this repository. If you plan to train and redistribute a commercial/permissive open-source model on your own recordings, configure `test/batch_label.py` with an **Apache 2.0 open-weight, distillation-permitted VLM** (such as `Qwen-VL`).

---

## Quickstart

### 0. Download Pre-Exported ONNX Models (Fastest Way to Test)
Download **`rfdetr-small-512.onnx`** (140 FPS), **`rfdetr-small-896.onnx`** (high-detail), and **`classes.txt`** from [**GitHub Releases (`v1.0.0`)**](https://github.com/Tarkys666/rust-vision-rfdetr-tensorrt/releases/tag/v1.0.0), then jump straight to [Step 2](#2-build--run-the-native-rust-tensorrt-visualizer-windows--nvidia-gpu).

### 1. Build Your Own Dataset & Train RF-DETR
```powershell
# 0. Install Python dependencies (use CUDA 12.6 PyTorch on NVIDIA GPUs)
python -m venv test\.venv
test\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
# Optional: TensorRT 10 DLLs for 140 FPS Rust inference
pip install --extra-index-url https://pypi.nvidia.com "tensorrt-cu12-libs>=10.7,<10.12"

# 1. Configure your OpenRouter API key
copy test\.env.example test\.env

# 2. Extract diverse frames from local gameplay recordings
python test/extract_frames.py --videos ./videos --count 500
# Or mine visually novel / hard frames using Active Learning:
python test/smart_mine.py --videos ./videos --pick 1000

# 3. Auto-label with a Vision-Language Model (strict JSON output)
python test/batch_label.py --model qwen/qwen3-vl-235b-a22b-instruct --workers 4

# 4. Map 57 ontology classes -> 25 balanced classes & export COCO zip
python test/prepare_yolo25.py
python test/export_coco_zip.py
# (Optional) Build HUD-anonymized COCO zip for privacy-safe sharing:
python test/build_public_dataset.py
```
Upload the exported COCO zip to Google Drive and run [`test/train_rfdetr_small_colab.ipynb`](test/train_rfdetr_small_colab.ipynb) (`512×512`) or [`test/train_rfdetr_small_896_colab.ipynb`](test/train_rfdetr_small_896_colab.ipynb) (`896×896` warm-start) to export your `.onnx` model.

### 2. Build & Run the Native Rust TensorRT Visualizer (Windows + NVIDIA GPU)
Requires the Rust toolchain (`cargo`) and CUDA 12 + cuDNN 9 + TensorRT 10 runtime DLLs (installed automatically inside `test/.venv` via `torch` + `tensorrt-cu12-libs`).

```powershell
cd rust_overlay
cargo build --release
cd ..

# Benchmark 100 frames (first run compiles & caches the FP16 TensorRT engine to trt_cache/)
.\rust_overlay\run_rust_overlay.ps1 -Model path\to\rfdetr-small.onnx -Bench

# Launch live click-through Direct2D visualizer (over recorded gameplay videos)
.\rust_overlay\run_rust_overlay.ps1 -Model path\to\rfdetr-small.onnx
```

**Global Hotkeys:**
- `F8` — Toggle overlay ON / OFF
- `F6` / `F7` — Adjust confidence threshold `-0.05` / `+0.05` (default `0.38`)
- `F9` — Exit cleanly

---

## Repository Structure

```text
.
├── rust_overlay/
│   ├── Cargo.toml                           # ort 2.0.0-rc.10 (CUDA + TensorRT 10) + windows 0.58
│   ├── run_rust_overlay.ps1                 # Launcher exposing CUDA 12 / cuDNN 9 / TensorRT 10 DLLs
│   └── src/
│       ├── main.rs                          # Dual-thread capture/inference worker + CLI (--bench, --no-trt)
│       ├── capture.rs                       # DXGI Desktop Duplication + 2x2 area-averaged ImageNet LUT
│       ├── detector.rs                      # Auto-resolution TensorRT FP16 engine cache + proximity dedup
│       └── overlay.rs                       # Click-through Direct2D center-dot + label renderer
├── test/
│   ├── classes.json                         # 57-class game ontology
│   ├── extract_frames.py                    # Multi-video frame extractor
│   ├── smart_mine.py                        # Active Learning + MobileNetV3 visual diversity miner
│   ├── batch_label.py                       # Parallel OpenRouter VLM JSON auto-labeler
│   ├── prepare_yolo25.py                    # 57 -> 25 class mapper & leakage-free train/val splitter
│   ├── export_coco_zip.py                   # COCO dataset exporter
│   ├── build_public_dataset.py              # HUD-anonymized dataset & preview generator
│   ├── compare_models.py                    # Leakage-free COCOeval head-to-head benchmark
│   ├── train_rfdetr_small_colab.ipynb       # Colab L4/A100 training notebook (512x512)
│   ├── train_rfdetr_small_896_colab.ipynb   # Colab A100 warm-start fine-tune notebook (896x896)
│   └── .env.example                         # Environment template
└── docs/
    ├── benchmark_fps_map.png                # RTX 4060 FPS & mAP benchmark chart
    ├── per_class_comparison.png             # Per-class AP@50 comparison chart
    ├── yolo_vs_rfdetr_visual.jpg            # Side-by-side YOLO11s vs RF-DETR-Small 896px visual
    ├── rfdetr_896_preview.jpg               # 2x2 multi-biome detection preview
    └── sample_anonymized.jpg                # HUD anonymization verification sample
```

## License

- Repository source code is released under the **MIT License** ([`LICENSE`](LICENSE)).
- **RF-DETR** architecture is licensed under **Apache 2.0**.
