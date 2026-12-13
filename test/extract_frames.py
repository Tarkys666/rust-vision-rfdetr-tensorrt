#!/usr/bin/env python3
"""
Extract N diverse, high-quality Rust frames spread across all videos in a local videos directory.
Supports --append mode to add new frames without overlapping timestamps already in frames_manifest.json,
and filters out dark night / inventory menu / duplicate frames before saving.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageStat

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEOS_DIR = Path.home() / "Videos"
DEFAULT_OUT_DIR = BASE_DIR / "dataset" / "images"


def probe_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v", "error",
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


def extract_frame_pil(video_path: Path, timestamp_s: float) -> Image.Image | None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{timestamp_s:.2f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "2",
        "pipe:1",
    ]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=20)
        if not raw:
            return None
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None


def frame_stats(img: Image.Image) -> tuple[float, float, float, list[int]]:
    gray = img.convert("L")
    stat = ImageStat.Stat(gray)
    mean_luma = stat.mean[0]
    std_luma = stat.stddev[0]

    # Check upper-half brightness/std to catch dark Rust inventory/crafting overlay screens
    w, h = gray.size
    upper = gray.crop((0, int(h * 0.08), w, int(h * 0.55)))
    upper_std = ImageStat.Stat(upper).stddev[0]

    thumb = list(gray.resize((24, 14), Image.Resampling.BILINEAR).get_flattened_data())
    return mean_luma, std_luma, upper_std, thumb


def thumb_mad(a: list[int], b: list[int]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def is_usable_frame(mean_luma: float, std_luma: float, upper_std: float) -> bool:
    # Skip pitch-black nights, loading screens, and matte dark inventory overlays
    if mean_luma < 30.0:
        return False
    if std_luma < 22.0:
        return False
    if upper_std < 18.0:
        return False
    return True


def allocate_counts(videos: list[tuple[Path, float]], target: int) -> list[int]:
    total_dur = sum(d for _, d in videos)
    counts = [max(2, int(round(target * (d / total_dur)))) for _, d in videos]
    while sum(counts) > target:
        idx = max(range(len(counts)), key=lambda i: counts[i])
        if counts[idx] > 1:
            counts[idx] -= 1
        else:
            break
    while sum(counts) < target:
        idx = max(range(len(counts)), key=lambda i: videos[i][1] / max(1, counts[i]))
        counts[idx] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract diverse Rust frames from Videos folder.")
    parser.add_argument("--videos-dir", default=str(DEFAULT_VIDEOS_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--count", type=int, default=1300, help="Target number of NEW frames to extract.")
    parser.add_argument("--quality", type=int, default=92)
    parser.add_argument("--append", action="store_true", help="Keep existing frames and avoid their timestamps.")
    parser.add_argument("--min-gap", type=float, default=12.0, help="Min seconds gap from existing timestamps.")
    args = parser.parse_args()

    videos_dir = Path(args.videos_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir.parent / "frames_manifest.json"

    existing_manifest: list[dict] = []
    existing_ts_by_video: dict[str, list[float]] = defaultdict(list)
    existing_files: set[str] = set()
    if args.append and manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in existing_manifest:
            existing_ts_by_video[item["video"]].append(float(item["timestamp_s"]))
            existing_files.add(item["file"])
        print(f"Append mode: loaded {len(existing_manifest)} existing frames to avoid overlapping.", flush=True)

    videos = find_unique_videos(videos_dir)
    if not videos:
        print(f"[!] No videos found in {videos_dir}")
        return 1

    counts = allocate_counts(videos, args.count)
    total_min = sum(d for _, d in videos) / 60.0
    print(f"Found {len(videos)} unique videos ({total_min:.1f} min total). Target new frames: {args.count}.", flush=True)

    new_manifest: list[dict] = []
    saved = 0

    for v_idx, ((v_path, dur), v_target) in enumerate(zip(videos, counts), 1):
        usable_start = min(15.0, dur * 0.04)
        usable_end = max(usable_start + 10.0, dur - 15.0)
        span = usable_end - usable_start
        step = span / max(1, v_target)

        used_ts = list(existing_ts_by_video.get(v_path.name, []))
        recent_thumbs: list[list[int]] = []
        v_saved = 0

        for slot in range(v_target):
            # Shift slightly off-center (0.37) so slots fall between batch-1 (0.5) timestamps
            base_ts = usable_start + (slot + 0.37) * step
            chosen_img = None
            chosen_ts = base_ts
            chosen_luma = 0.0
            chosen_thumb = None

            offsets = [0.0, step * 0.28, -step * 0.28, step * 0.45, -step * 0.45]
            for off in offsets:
                ts = max(5.0, min(dur - 5.0, base_ts + off))
                if any(abs(ts - old_t) < args.min_gap for old_t in used_ts):
                    continue
                img = extract_frame_pil(v_path, ts)
                if img is None:
                    continue
                mean_l, std_l, upper_std, thumb = frame_stats(img)
                if not is_usable_frame(mean_l, std_l, upper_std):
                    continue
                if any(thumb_mad(thumb, prev) < 7.0 for prev in recent_thumbs[-8:]):
                    continue
                chosen_img = img
                chosen_ts = ts
                chosen_luma = mean_l
                chosen_thumb = thumb
                break

            if chosen_img is None:
                continue

            mins = int(chosen_ts // 60)
            secs = int(chosen_ts % 60)
            fname = f"v{v_idx:02d}_{mins:03d}m{secs:02d}s.jpg"
            if fname in existing_files or (out_dir / fname).exists():
                fname = f"v{v_idx:02d}_{mins:03d}m{secs:02d}s_b2.jpg"
            out_path = out_dir / fname
            chosen_img.save(out_path, format="JPEG", quality=args.quality)
            existing_files.add(fname)
            used_ts.append(chosen_ts)
            recent_thumbs.append(chosen_thumb)
            v_saved += 1
            saved += 1
            new_manifest.append(
                {
                    "file": fname,
                    "video": v_path.name,
                    "timestamp_s": round(chosen_ts, 2),
                    "mean_luma": round(chosen_luma, 1),
                    "size": list(chosen_img.size),
                }
            )

        print(f"  [{v_idx:02d}/{len(videos):02d}] {v_path.name:44s} -> +{v_saved:3d}/{v_target:3d} frames (new total: {saved})", flush=True)

    combined = existing_manifest + new_manifest
    manifest_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone! Extracted {saved} NEW frames (grand total: {len(combined)}) into: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
