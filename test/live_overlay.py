#!/usr/bin/env python3
"""
High-FPS Passive Screen Overlay for Rust RF-DETR-Small (DXGI + FP16 on RTX 4060).
- Draws ONLY a tiny center dot + class name & confidence (NO bounding boxes).
- Uses DXGI Desktop Duplication (dxcam) + OpenCV resize + compiled FP16 inference (no PIL copy bottleneck).
- Fully transparent, click-through Windows overlay (does not touch game memory/processes).
- Global hotkeys:
    F8      : Toggle ON / OFF (when OFF, screen is completely clear and GPU pauses)
    F6 / F7 : Decrease / Increase confidence threshold (-0.05 / +0.05)
    F9      : Exit cleanly
"""

from __future__ import annotations

import argparse
import colorsys
import ctypes
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
CLASSES_25_FILE = BASE_DIR / "dataset_25class" / "classes.txt"
RFDETR_WEIGHTS = BASE_DIR / "runs" / "rfdetr_small_v1" / "checkpoint_best_total.pth"
YOLO_WEIGHTS = BASE_DIR / "runs" / "rust25_v3" / "weights" / "best.pt"

# Win32 constants
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

VK_F6 = 0x75
VK_F7 = 0x76
VK_F8 = 0x77
VK_F9 = 0x78

TRANSPARENT_KEY = "#010203"


def enable_dpi_awareness() -> None:
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def make_window_clickthrough(hwnd: int) -> None:
    user32 = ctypes.windll.user32
    style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)


def key_pressed_edge(vk: int, prev_state: dict[int, bool]) -> bool:
    down = bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
    was = prev_state.get(vk, False)
    prev_state[vk] = down
    return down and not was


def class_hex_color(cid: int) -> str:
    custom = {
        0: "#FF3B30",   # player -> bright red
        1: "#FF9500",   # sleeper -> orange
        3: "#FFD60A",   # ore_node -> gold/yellow
        14: "#FF2D55",  # turret_trap -> hot pink
        18: "#32ADE6",  # barrel -> sky blue
        19: "#30D158",  # loot_crate -> bright green
        21: "#BF5AF2",  # item_drop -> purple
        22: "#64D2FF",  # vehicle -> cyan
    }
    if cid in custom:
        return custom[cid]
    hue = (cid * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.78, 0.98)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


def load_class_names() -> dict[int, str]:
    lines = [l.strip() for l in CLASSES_25_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {i: name for i, name in enumerate(lines)}


class FastScreenGrabber:
    """DXGI Desktop Duplication (dxcam) with automatic fallback to mss."""

    def __init__(self, monitor_idx: int = 1) -> None:
        self.use_dxcam = False
        self.cam = None
        self.sct = None
        self.left = 0
        self.top = 0
        self.width = 1920
        self.height = 1080

        # Get exact monitor geometry from mss
        import mss
        with mss.MSS() as sct:
            mon = sct.monitors[monitor_idx]
            self.left = mon["left"]
            self.top = mon["top"]
            self.width = mon["width"]
            self.height = mon["height"]

        try:
            import dxcam
            cam = dxcam.create(output_idx=max(0, monitor_idx - 1), output_color="RGB")
            cam.start(target_fps=144, video_mode=True)
            # Wait briefly for first DXGI frame
            got = None
            for _ in range(30):
                got = cam.get_latest_frame()
                if got is not None:
                    break
                time.sleep(0.01)
            if got is not None:
                self.cam = cam
                self.use_dxcam = True
                self.height, self.width = got.shape[:2]
                print(f"Screen capture: DXGI dxcam ({self.width}x{self.height} @ 144Hz)", flush=True)
            else:
                cam.stop()
        except Exception as exc:
            print(f"DXGI unavailable ({exc}), falling back to mss.", flush=True)

        if not self.use_dxcam:
            import mss
            self.sct = mss.MSS()
            self.mon_rect = {"left": self.left, "top": self.top, "width": self.width, "height": self.height}
            print(f"Screen capture: mss GDI ({self.width}x{self.height})", flush=True)

    def grab_rgb(self) -> np.ndarray:
        if self.use_dxcam and self.cam is not None:
            return self.cam.get_latest_frame()
        raw = np.asarray(self.sct.grab(self.mon_rect))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)

    def close(self) -> None:
        if self.cam is not None:
            try:
                self.cam.stop()
            except Exception:
                pass
        if self.sct is not None:
            try:
                self.sct.close()
            except Exception:
                pass


class Detector:
    def __init__(self, backend: str, weights: Path, num_classes: int) -> None:
        self.backend = backend
        self.rf_size = 512
        if backend == "rfdetr":
            from rfdetr import RFDETRSmall
            print(f"Loading RF-DETR-Small ({weights.name}) + FP16 compile...", flush=True)
            base = RFDETRSmall(pretrain_weights=str(weights), num_classes=num_classes)
            self.predictor = base.inference(dtype=torch.float16)
            dummy = np.zeros((self.rf_size, self.rf_size, 3), dtype=np.uint8)
            for _ in range(5):
                self.predictor.predict(dummy, threshold=0.35, include_source_image=False)
            torch.cuda.synchronize()
            print("RF-DETR-Small FP16 ready!", flush=True)
        else:
            from ultralytics import YOLO
            print(f"Loading YOLO11s ({weights.name})...", flush=True)
            self.yolo = YOLO(str(weights))
            dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
            self.yolo.predict(dummy, imgsz=800, conf=0.35, device=0, verbose=False)
            torch.cuda.synchronize()
            print("YOLO11s ready!", flush=True)

    def detect_rgb(self, frame_rgb: np.ndarray, threshold: float) -> list[tuple[float, float, int, float]]:
        h, w = frame_rgb.shape[:2]
        if self.backend == "rfdetr":
            # Fast C++ OpenCV resize straight to 512x512 (avoids slow PIL copy + resize!)
            small = cv2.resize(frame_rgb, (self.rf_size, self.rf_size), interpolation=cv2.INTER_LINEAR)
            dets = self.predictor.predict(small, threshold=threshold, include_source_image=False)
            if len(dets.xyxy) == 0:
                return []
            sx = w / float(self.rf_size)
            sy = h / float(self.rf_size)
            out = []
            for (x1, y1, x2, y2), cid, conf in zip(dets.xyxy, dets.class_id, dets.confidence):
                out.append((float((x1 + x2) * 0.5 * sx), float((y1 + y2) * 0.5 * sy), int(cid), float(conf)))
            return out
        else:
            bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            r = self.yolo.predict(bgr, imgsz=800, conf=threshold, device=0, verbose=False)[0]
            out = []
            if len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), cid, conf in zip(xyxy, clss, confs):
                    out.append((float((x1 + x2) * 0.5), float((y1 + y2) * 0.5), int(cid), float(conf)))
            return out


def main() -> int:
    parser = argparse.ArgumentParser(description="High-FPS DXGI click-through dot+label Rust detector overlay.")
    parser.add_argument("--backend", choices=["rfdetr", "yolo"], default="rfdetr")
    parser.add_argument("--conf", type=float, default=0.38, help="Initial confidence threshold (default: 0.38).")
    parser.add_argument("--monitor", type=int, default=1, help="Monitor index (1 = primary monitor).")
    parser.add_argument("--hide-hud", action="store_true", help="Hide the tiny top-left FPS/status bar.")
    args = parser.parse_args()

    enable_dpi_awareness()
    id_to_name = load_class_names()
    weights = RFDETR_WEIGHTS if args.backend == "rfdetr" else YOLO_WEIGHTS
    detector = Detector(args.backend, weights, len(id_to_name))
    grabber = FastScreenGrabber(args.monitor)
    mon_left, mon_top, mon_w, mon_h = grabber.left, grabber.top, grabber.width, grabber.height

    state_lock = threading.Lock()
    state = {
        "enabled": True,
        "running": True,
        "threshold": args.conf,
        "detections": [],
        "fps": 0.0,
        "status_flash_until": time.perf_counter() + 2.5,
    }

    def inference_loop() -> None:
        fps_smooth = 0.0
        while True:
            with state_lock:
                if not state["running"]:
                    break
                enabled = state["enabled"]
                thresh = state["threshold"]

            if not enabled:
                time.sleep(0.05)
                continue

            t0 = time.perf_counter()
            frame_rgb = grabber.grab_rgb()
            dets = detector.detect_rgb(frame_rgb, thresh)
            dt = max(1e-4, time.perf_counter() - t0)
            cur_fps = 1.0 / dt
            fps_smooth = cur_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * cur_fps)

            with state_lock:
                state["detections"] = dets
                state["fps"] = fps_smooth

    worker = threading.Thread(target=inference_loop, daemon=True)
    worker.start()

    root = tk.Tk()
    root.title("Rust AI Dot Overlay")
    root.overrideredirect(True)
    root.geometry(f"{mon_w}x{mon_h}+{mon_left}+{mon_top}")
    root.configure(bg=TRANSPARENT_KEY)
    root.attributes("-topmost", True)
    root.attributes("-transparentcolor", TRANSPARENT_KEY)

    canvas = tk.Canvas(root, width=mon_w, height=mon_h, bg=TRANSPARENT_KEY, highlightthickness=0, bd=0)
    canvas.pack(fill=tk.BOTH, expand=True)

    root.update_idletasks()
    hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
    if not hwnd:
        hwnd = root.winfo_id()
    make_window_clickthrough(hwnd)

    key_prev: dict[int, bool] = {}
    label_font = ("Segoe UI", 9, "bold")
    hud_font = ("Consolas", 10, "bold")
    model_tag = "RF-DETR-Small DXGI+FP16" if args.backend == "rfdetr" else "YOLO11s DXGI"

    print(
        f"\nOverlay ACTIVE on monitor {args.monitor} ({mon_w}x{mon_h})!\n"
        "  [F8]      Toggle ON / OFF\n"
        "  [F6 / F7] Threshold -0.05 / +0.05\n"
        "  [F9]      Exit\n",
        flush=True,
    )

    def ui_tick() -> None:
        if key_pressed_edge(VK_F9, key_prev):
            with state_lock:
                state["running"] = False
            root.destroy()
            return

        if key_pressed_edge(VK_F8, key_prev):
            with state_lock:
                state["enabled"] = not state["enabled"]
                state["status_flash_until"] = time.perf_counter() + 1.8
                if not state["enabled"]:
                    state["detections"] = []

        if key_pressed_edge(VK_F6, key_prev):
            with state_lock:
                state["threshold"] = max(0.10, round(state["threshold"] - 0.05, 2))
                state["status_flash_until"] = time.perf_counter() + 1.8

        if key_pressed_edge(VK_F7, key_prev):
            with state_lock:
                state["threshold"] = min(0.90, round(state["threshold"] + 0.05, 2))
                state["status_flash_until"] = time.perf_counter() + 1.8

        with state_lock:
            enabled = state["enabled"]
            dets = list(state["detections"])
            fps = state["fps"]
            thresh = state["threshold"]
            flash = time.perf_counter() < state["status_flash_until"]

        canvas.delete("all")

        if enabled:
            r = 3.5
            for cx, cy, cid, conf in dets:
                color = class_hex_color(cid)
                cname = id_to_name.get(cid, str(cid))
                text = f"{cname} {int(round(conf * 100))}%"

                canvas.create_oval(cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1, fill="#080808", outline="")
                canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=color, outline="")

                tx, ty = cx + 7, cy
                canvas.create_text(tx + 1, ty + 1, text=text, fill="#080808", font=label_font, anchor="w")
                canvas.create_text(tx, ty, text=text, fill=color, font=label_font, anchor="w")

            if not args.hide_hud:
                hud = f"{model_tag} | {fps:4.0f} FPS | {len(dets):2d} obj | conf>={thresh:.2f} | [F8] Kapat  [F6/F7] Esik  [F9] Cikis"
                canvas.create_rectangle(10, 8, 675, 30, fill="#111111", outline="#333333")
                canvas.create_text(18, 19, text=hud, fill="#EAEAEA", font=hud_font, anchor="w")
        elif flash:
            canvas.create_rectangle(10, 8, 225, 30, fill="#111111", outline="#444444")
            canvas.create_text(18, 19, text="[F8] OVERLAY KAPALI", fill="#FF9500", font=hud_font, anchor="w")

        root.after(14, ui_tick)  # ~70 Hz UI refresh

    root.after(14, ui_tick)
    try:
        root.mainloop()
    finally:
        with state_lock:
            state["running"] = False
        worker.join(timeout=2.0)
        grabber.close()
    print("Overlay closed cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
