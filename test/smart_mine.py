#!/usr/bin/env python3
"""
Smart Active-Learning + Visual-Diversity Frame Miner for Rust YOLO ("Data Engine").
100% local on RTX 4060 ($0 API cost).

How it works:
1. Embeds all existing dataset images with MobileNetV3-Large (cached on disk).
2. Rapidly samples candidate frames across all videos in the configured videos directory
   avoiding existing timestamps, dark nights, blurry frames, and matte menus.
3. Runs our current YOLO model (rust25_v2/weights/best.pt) on every candidate to measure:
   - Visual novelty (cosine distance from all existing + newly selected frames)
   - Model uncertainty (boxes with 0.14 <= conf <= 0.48)
   - Rare / weak class hits (player, ore_node, turret_trap, barrel, loot_crate, vehicle, etc.)
   - Blind-spot frames (sharp, rich scene where YOLO detects almost nothing)
4. Greedily selects the top-N mutually diverse, highest-value frames and writes a quality report.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageStat
from torchvision import models, transforms
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEOS_DIR = Path.home() / "Videos"
DATASET_DIR = BASE_DIR / "dataset"
DEFAULT_WEIGHTS = BASE_DIR / "runs" / "rust25_v2" / "weights" / "best.pt"
DEFAULT_OUT_DIR = BASE_DIR / "mined_preview"
EMB_CACHE = DATASET_DIR / "embeddings_mobilenetv3.pt"

# Weak or high-priority classes from rust25_v2 (class IDs in dataset_25class)
RARE_PRIORITY_WEIGHTS: dict[int, float] = {
    0: 1.4,   # player (high priority!)
    1: 1.2,   # sleeper
    3: 1.4,   # ore_node
    5: 1.3,   # harvestable_plant
    10: 1.2,  # door_open
    11: 1.1,  # window_bar
    12: 1.2,  # ladder_stairs
    14: 1.5,  # turret_trap
    16: 1.2,  # base_station
    18: 1.3,  # barrel
    19: 1.3,  # loot_crate
    21: 1.2,  # item_drop
    22: 1.3,  # vehicle
}


def probe_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8", errors="ignore").strip()
    return float(out) if out else 0.0


def find_unique_videos(videos_dir: Path) -> list[tuple[Path, float]]:
    all_vids = sorted(
        p for p in videos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".mkv", ".mp4", ".mov", ".avi", ".webm"}
    )
    prefixes_with_cut = {
        p.stem.replace(" - sessiz kesildi", "")
        for p in all_vids
        if " - sessiz kesildi" in p.stem
    }
    selected: list[tuple[Path, float]] = []
    for p in all_vids:
        if " - sessiz kesildi" not in p.stem and p.stem in prefixes_with_cut:
            continue
        dur = probe_duration(p)
        if dur >= 30.0:
            selected.append((p, dur))
    return selected


def extract_frame_bytes(video_path: Path, ts: float) -> bytes | None:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{ts:.2f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "3",
        "pipe:1",
    ]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=18)
        return raw if raw else None
    except Exception:
        return None


def quality_check(img_pil: Image.Image) -> tuple[bool, dict[str, float]]:
    """Filter out dark nights, blurry motion frames, and flat inventory/loading menus."""
    small = img_pil.resize((320, 180), Image.Resampling.BILINEAR)
    arr = np.asarray(small)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)

    mean_luma = float(gray.mean())
    std_luma = float(gray.std())
    upper_std = float(gray[14:100, :].std())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_sat = float(hsv[:, :, 1].mean())

    # Detect Rust "YÜKLENİYOR / LOADING" screen: dark bottom footer + missing colored HUD bars at bottom-right
    bottom_luma = float(gray[158:180, :].mean())
    hud_br_sat = float(hsv[155:178, 285:318, 1].mean())

    metrics = {
        "mean_luma": round(mean_luma, 1),
        "std_luma": round(std_luma, 1),
        "upper_std": round(upper_std, 1),
        "sharpness": round(lap_var, 1),
        "saturation": round(mean_sat, 1),
        "bottom_luma": round(bottom_luma, 1),
        "hud_br_sat": round(hud_br_sat, 1),
    }

    if mean_luma < 32.0:
        return False, metrics
    if std_luma < 24.0:
        return False, metrics
    if upper_std < 20.0:
        return False, metrics
    if lap_var < 45.0:  # motion blur / flat UI
        return False, metrics
    if bottom_luma < 38.0 and hud_br_sat < 48.0:  # Rust loading / main menu screen
        return False, metrics
    return True, metrics


class VisualEmbedder:
    def __init__(self, device: str) -> None:
        self.device = device
        weights = models.MobileNet_V3_Large_Weights.DEFAULT
        net = models.mobilenet_v3_large(weights=weights)
        net.classifier = torch.nn.Identity()
        self.net = net.to(device).eval()
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.inference_mode()
    def embed_pil_batch(self, images: list[Image.Image], batch_size: int = 64) -> torch.Tensor:
        out: list[torch.Tensor] = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.tf(im) for im in images[i : i + batch_size]]).to(self.device)
            feats = self.net(batch)
            feats = F.normalize(feats, p=2, dim=1)
            out.append(feats.cpu())
        return torch.cat(out, dim=0) if out else torch.empty((0, 960))

    def build_or_load_existing_bank(self, images_dir: Path) -> torch.Tensor:
        files = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        cached_map: dict[str, torch.Tensor] = {}
        if EMB_CACHE.exists():
            saved = torch.load(EMB_CACHE, map_location="cpu", weights_only=True)
            cached_map = dict(zip(saved["names"], saved["embs"]))

        missing = [p for p in files if p.name not in cached_map]
        if missing:
            print(f"Embedding {len(missing)} existing dataset images (cached: {len(cached_map)})...", flush=True)
            pil_batch: list[Image.Image] = []
            name_batch: list[str] = []
            for p in missing:
                try:
                    with Image.open(p) as im:
                        pil_batch.append(im.convert("RGB"))
                        name_batch.append(p.name)
                except Exception:
                    continue
                if len(pil_batch) >= 128:
                    embs = self.embed_pil_batch(pil_batch)
                    for n, e in zip(name_batch, embs):
                        cached_map[n] = e
                    pil_batch.clear()
                    name_batch.clear()
            if pil_batch:
                embs = self.embed_pil_batch(pil_batch)
                for n, e in zip(name_batch, embs):
                    cached_map[n] = e
            names_all = sorted(cached_map.keys())
            embs_all = torch.stack([cached_map[n] for n in names_all])
            torch.save({"names": names_all, "embs": embs_all}, EMB_CACHE)
            print(f"Saved embedding bank ({len(names_all)} images) -> {EMB_CACHE}", flush=True)

        valid_embs = [cached_map[p.name] for p in files if p.name in cached_map]
        return torch.stack(valid_embs) if valid_embs else torch.empty((0, 960))


def main() -> int:
    parser = argparse.ArgumentParser(description="Active-Learning + Visual-Diversity Rust Frame Miner.")
    parser.add_argument("--videos-dir", default=str(DEFAULT_VIDEOS_DIR))
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--scan", type=int, default=800, help="Total candidate timestamps to scan across videos (default: 800).")
    parser.add_argument("--select", type=int, default=60, help="Top-N diverse high-value frames to keep (default: 60).")
    parser.add_argument("--min-gap", type=float, default=6.0, help="Min seconds away from existing dataset timestamps.")
    parser.add_argument("--max-sim", type=float, default=0.86, help="Max cosine similarity allowed against existing/selected bank.")
    parser.add_argument("--ffmpeg-workers", type=int, default=4)
    parser.add_argument("--commit", action="store_true", help="Also copy selected frames directly into test/dataset/images/ for Ember labeling.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Smart Data Engine starting on device={device}", flush=True)

    # 1. Load existing timestamps & visual embedding bank
    manifest_path = DATASET_DIR / "frames_manifest.json"
    existing_ts: dict[str, list[float]] = defaultdict(list)
    existing_manifest: list[dict] = []
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for m in existing_manifest:
            existing_ts[m["video"]].append(float(m["timestamp_s"]))

    embedder = VisualEmbedder(device)
    bank = embedder.build_or_load_existing_bank(DATASET_DIR / "images").to(device)
    print(f"Existing bank loaded: {bank.shape[0]} frames on {device}", flush=True)

    # 2. Plan non-overlapping candidate timestamps across all unique videos
    videos = find_unique_videos(Path(args.videos_dir))
    if not videos:
        print(f"[!] No videos found in {args.videos_dir}")
        return 1

    total_dur = sum(d for _, d in videos)
    jobs: list[tuple[int, Path, float]] = []
    for v_idx, (v_path, dur) in enumerate(videos, 1):
        v_scan = max(6, int(round(args.scan * (dur / total_dur))))
        start_s = min(15.0, dur * 0.03)
        end_s = max(start_s + 10.0, dur - 15.0)
        step = (end_s - start_s) / max(1, v_scan)
        used = existing_ts.get(v_path.name, [])
        for slot in range(v_scan):
            ts = start_s + (slot + 0.23) * step
            # Nudge if too close to existing frame
            if any(abs(ts - u) < args.min_gap for u in used):
                ts2 = ts + min(step * 0.4, args.min_gap + 1.5)
                if ts2 < end_s and not any(abs(ts2 - u) < args.min_gap for u in used):
                    ts = ts2
                else:
                    continue
            jobs.append((v_idx, v_path, ts))

    print(f"Scanning {len(jobs)} candidate timestamps across {len(videos)} videos ({args.ffmpeg_workers} workers)...", flush=True)

    # 3. Extract & quality-filter candidates in parallel
    def fetch_candidate(job: tuple[int, Path, float]) -> dict[str, Any] | None:
        v_idx, v_path, ts = job
        raw = extract_frame_bytes(v_path, ts)
        if not raw:
            return None
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            return None
        ok, qm = quality_check(img)
        if not ok:
            return None
        return {
            "v_idx": v_idx,
            "video": v_path.name,
            "ts": ts,
            "raw_bytes": raw,
            "img": img,
            "quality": qm,
        }

    candidates: list[dict[str, Any]] = []
    rejected = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.ffmpeg_workers) as ex:
        for i, res in enumerate(ex.map(fetch_candidate, jobs), 1):
            if res is not None:
                candidates.append(res)
            else:
                rejected += 1
            if i % 150 == 0 or i == len(jobs):
                print(f"  Scanned {i}/{len(jobs)} | usable={len(candidates)} | filtered_out={rejected}", flush=True)

    if not candidates:
        print("[!] No usable candidates found.")
        return 1

    # 4. Embed all usable candidates on GPU & compute initial visual novelty against existing bank
    print(f"Computing visual novelty embeddings for {len(candidates)} usable frames...", flush=True)
    cand_embs = embedder.embed_pil_batch([c["img"] for c in candidates], batch_size=64).to(device)
    if bank.shape[0] > 0:
        sim_matrix = cand_embs @ bank.T  # (N_cand, N_bank)
        max_existing_sim = sim_matrix.max(dim=1).values.cpu().numpy()
    else:
        max_existing_sim = np.zeros(len(candidates), dtype=np.float32)

    # 5. Run YOLO v2 inference on all candidates for uncertainty + rare-class + blind-spot scoring
    print(f"Running YOLO ({Path(args.weights).name}) active-learning scan on {len(candidates)} frames...", flush=True)
    yolo = YOLO(str(args.weights))
    names = yolo.names

    for idx in range(0, len(candidates), 16):
        batch_imgs = [c["img"] for c in candidates[idx : idx + 16]]
        preds = yolo.predict(batch_imgs, imgsz=800, conf=0.14, device=0 if device == "cuda" else "cpu", verbose=False)
        for c, pred in zip(candidates[idx : idx + 16], preds):
            boxes = pred.boxes
            n_boxes = len(boxes)
            confs = boxes.conf.cpu().numpy().tolist() if n_boxes > 0 else []
            clss = [int(x) for x in boxes.cls.cpu().numpy().tolist()] if n_boxes > 0 else []

            # Uncertainty: detections in the confusing zone [0.14, 0.48]
            uncertain = [cf for cf in confs if 0.14 <= cf <= 0.48]
            uncertainty_score = min(1.0, len(uncertain) / 6.0)

            # Rare / weak class hits
            rare_hits = [names[cid] for cid in clss if cid in RARE_PRIORITY_WEIGHTS]
            rare_score = min(1.0, sum(RARE_PRIORITY_WEIGHTS.get(cid, 0.0) for cid in set(clss)) / 3.5)

            # Blind-spot: sharp rich scene (not menu/fog) where YOLO found <= 1 box
            is_blind_spot = (n_boxes <= 1 and c["quality"]["sharpness"] >= 120.0 and c["quality"]["mean_luma"] >= 55.0)
            blind_score = 0.65 if is_blind_spot else 0.0

            c["yolo_n"] = n_boxes
            c["uncertain_n"] = len(uncertain)
            c["rare_hits"] = sorted(set(rare_hits))
            c["blind_spot"] = is_blind_spot
            c["uncertainty_score"] = uncertainty_score
            c["rare_score"] = rare_score
            c["blind_score"] = blind_score
            c["pred_plot"] = pred.plot()  # BGR numpy array for visual inspection

    # 6. Combine scores and run greedy mutually-diverse selection
    for i, c in enumerate(candidates):
        sim = float(max_existing_sim[i])
        novelty = max(0.0, 1.0 - sim)  # typically 0.05..0.55
        novelty_norm = min(1.0, novelty / 0.35)
        c["existing_sim"] = sim
        c["novelty"] = novelty
        c["score"] = (
            0.45 * novelty_norm
            + 0.25 * c["rare_score"]
            + 0.20 * c["uncertainty_score"]
            + 0.10 * c["blind_score"]
        )

    order = sorted(range(len(candidates)), key=lambda i: -candidates[i]["score"])
    selected_indices: list[int] = []
    selected_embs: list[torch.Tensor] = []

    for idx in order:
        if len(selected_indices) >= args.select:
            break
        c = candidates[idx]
        if c["existing_sim"] > args.max_sim:
            continue
        emb = cand_embs[idx]
        if selected_embs:
            sel_mat = torch.stack(selected_embs)
            if float((sel_mat @ emb).max().item()) > args.max_sim:
                continue
        selected_indices.append(idx)
        selected_embs.append(emb)

    # Relax max_sim slightly if fewer than requested passed strict threshold
    if len(selected_indices) < args.select:
        for idx in order:
            if len(selected_indices) >= args.select:
                break
            if idx in selected_indices:
                continue
            emb = cand_embs[idx]
            if selected_embs:
                sel_mat = torch.stack(selected_embs)
                if float((sel_mat @ emb).max().item()) > 0.92:
                    continue
            selected_indices.append(idx)
            selected_embs.append(emb)

    # 7. Save mined frames, YOLO overlay previews, and detailed quality report
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    raw_out = out_dir / "images"
    vis_out = out_dir / "yolo_v2_view"
    raw_out.mkdir(parents=True, exist_ok=True)
    vis_out.mkdir(parents=True, exist_ok=True)

    video_dist: Counter[str] = Counter()
    rare_dist: Counter[str] = Counter()
    report_rows: list[str] = []
    committed_entries: list[dict] = []

    for rank, idx in enumerate(selected_indices, 1):
        c = candidates[idx]
        mins = int(c["ts"] // 60)
        secs = int(c["ts"] % 60)
        fname = f"mine_v{c['v_idx']:02d}_{mins:03d}m{secs:02d}s.jpg"

        # Save original clean frame
        (raw_out / fname).write_bytes(c["raw_bytes"])
        # Save YOLO v2 overlay preview so user can inspect what v2 saw vs missed
        cv2.imwrite(str(vis_out / f"{rank:03d}_{fname}"), c["pred_plot"], [cv2.IMWRITE_JPEG_QUALITY, 88])

        if args.commit:
            shutil.copy2(raw_out / fname, DATASET_DIR / "images" / fname)
            committed_entries.append({
                "file": fname,
                "video": c["video"],
                "timestamp_s": round(c["ts"], 2),
                "mean_luma": c["quality"]["mean_luma"],
                "size": list(c["img"].size),
                "mined_score": round(c["score"], 3),
            })

        video_dist[c["video"]] += 1
        for rh in c["rare_hits"]:
            rare_dist[rh] += 1

        reasons = []
        if c["novelty"] >= 0.25:
            reasons.append(f"novelty={c['novelty']:.2f}")
        if c["rare_hits"]:
            reasons.append("rare:" + ",".join(c["rare_hits"][:3]))
        if c["uncertain_n"] >= 2:
            reasons.append(f"uncertain={c['uncertain_n']}")
        if c["blind_spot"]:
            reasons.append("BLIND-SPOT")
        reason_str = " | ".join(reasons) or f"novelty={c['novelty']:.2f}"
        report_rows.append(
            f"| {rank} | `{fname}` | {c['score']:.3f} | {c['existing_sim']:.3f} | "
            f"{c['yolo_n']} ({c['uncertain_n']}?) | {reason_str} |"
        )

    if args.commit and committed_entries:
        existing_manifest.extend(committed_entries)
        manifest_path.write_text(json.dumps(existing_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compute comparative quality stats: All usable candidates vs Selected top-N
    all_sims = [float(max_existing_sim[i]) for i in range(len(candidates))]
    sel_sims = [candidates[i]["existing_sim"] for i in selected_indices]
    all_rare_pct = 100.0 * sum(1 for c in candidates if c["rare_hits"]) / len(candidates)
    sel_rare_pct = 100.0 * sum(1 for i in selected_indices if candidates[i]["rare_hits"]) / max(1, len(selected_indices))
    all_unc = np.mean([c["uncertain_n"] for c in candidates])
    sel_unc = np.mean([candidates[i]["uncertain_n"] for i in selected_indices])
    blind_n = sum(1 for i in selected_indices if candidates[i]["blind_spot"])
    elapsed = time.perf_counter() - t0

    md = [
        "# Smart Data Engine — Active Learning Mining Quality Report",
        "",
        f"- **Scanned Candidates:** {len(jobs)} timestamps → **{len(candidates)}** usable ({rejected} dark/blurry/menu filtered out)",
        f"- **Selected Top-N:** **{len(selected_indices)}** mutually diverse frames in **{elapsed:.1f}s** ($0 API cost)",
        f"- **Committed to Dataset:** `{args.commit}`",
        "",
        "## Quality Proof: Random Usable Frames vs Smart-Mined Frames",
        "| Metric | Random Usable Pool | **Smart-Mined Top-N** | Improvement |",
        "|---|---:|---:|---|",
        f"| Avg Cosine Similarity to Old 1,949 Frames *(lower = newer scenes)* | {np.mean(all_sims):.3f} | **{np.mean(sel_sims):.3f}** | **{(np.mean(all_sims) - np.mean(sel_sims)):+.3f} more novel** |",
        f"| Frames Containing Rare/Weak Classes | {all_rare_pct:.1f}% | **{sel_rare_pct:.1f}%** | **{sel_rare_pct - all_rare_pct:+.1f}%** |",
        f"| Avg Uncertain Detections per Frame | {all_unc:.2f} | **{sel_unc:.2f}** | **{sel_unc - all_unc:+.2f}** |",
        f"| Blind-Spot Frames Found (Rich scene, <=1 box) | {sum(1 for c in candidates if c['blind_spot'])} | **{blind_n}** | High-value unknowns |",
        "",
        "## Rare/Priority Classes Captured in Selected Frames",
        ", ".join(f"`{k}`: {v}" for k, v in rare_dist.most_common()) or "None",
        "",
        "## Top 25 Selected Frames",
        "| # | File | Score | Max Sim | YOLO Boxes (Uncertain) | Why Selected |",
        "|---:|---|---:|---:|---|---|",
        *report_rows[:25],
    ]
    report_path = out_dir / "mine_report.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\nDONE in {elapsed:.1f}s! Quality report -> {report_path}")
    print(f"Avg similarity to old dataset: random={np.mean(all_sims):.3f} -> smart-mined={np.mean(sel_sims):.3f}")
    print(f"Rare-class hit rate:           random={all_rare_pct:.1f}% -> smart-mined={sel_rare_pct:.1f}%")
    print(f"Uncertain boxes/frame:         random={all_unc:.2f} -> smart-mined={sel_unc:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
