mod capture;
mod detector;
mod overlay;

use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};

use capture::DxgiCapturer;
use detector::RfDetrDetector;
use overlay::{run_overlay_loop, SharedState};

fn load_classes(path: &PathBuf) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read classes file: {}", path.display()))?;
    Ok(text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect())
}

fn main() -> Result<()> {
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    let args: Vec<String> = std::env::args().collect();
    let mut model_path = PathBuf::from(r"test\runs\rfdetr_small_v1\rfdetr-small.onnx");
    let mut classes_path = PathBuf::from(r"test\dataset_25class\classes.txt");
    let mut initial_conf = 0.38f32;
    let mut monitor_idx = 0u32;
    let mut hide_hud = false;
    let mut bench_frames: usize = 0;
    let mut use_trt = true;
    let mut test_bin: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--classes" if i + 1 < args.len() => {
                classes_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--conf" if i + 1 < args.len() => {
                initial_conf = args[i + 1].parse().unwrap_or(0.38);
                i += 2;
            }
            "--monitor" if i + 1 < args.len() => {
                monitor_idx = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--hide-hud" => {
                hide_hud = true;
                i += 1;
            }
            "--bench" => {
                bench_frames = 100;
                i += 1;
            }
            "--no-trt" => {
                use_trt = false;
                i += 1;
            }
            "--test-bin" if i + 1 < args.len() => {
                test_bin = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let class_names = load_classes(&classes_path)?;
    println!("Loaded {} Rust classes.", class_names.len());
    println!(
        "Loading ONNX model ({}): {}",
        if use_trt { "TensorRT FP16 + cache" } else { "CUDA" },
        model_path.display()
    );

    let mut detector = RfDetrDetector::new(&model_path, class_names.len(), use_trt)?;
    let input_size = detector.input_size;
    let backend_label = detector.backend_label.clone();
    let mut capturer = DxgiCapturer::new(monitor_idx, input_size)?;
    let (mon_w, mon_h) = (capturer.width, capturer.height);
    println!(
        "DXGI Desktop Duplication ready: {}x{} -> 2x2 area-avg {}x{}",
        mon_w, mon_h, input_size, input_size
    );

    let mut nchw_buf = vec![0.0f32; 3 * input_size * input_size];

    // Warmup GPU kernels
    for _ in 0..5 {
        let _ = detector.detect(&nchw_buf, mon_w as f32, mon_h as f32, initial_conf)?;
    }
    println!("CUDA warmup complete!");

    if let Some(bin_path) = test_bin {
        let bytes = std::fs::read(&bin_path)?;
        let floats: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let dets = detector.detect(&floats, 1440.0, 1080.0, initial_conf)?;
        println!("TEST_BIN ({}) detections={}:", detector.backend_label, dets.len());
        for d in dets.iter().take(12) {
            let name = class_names.get(d.class_id).map(|s| s.as_str()).unwrap_or("?");
            println!("  {:14} conf={:.3}  center=({:.0}, {:.0})", name, d.conf, d.cx, d.cy);
        }
        return Ok(());
    }

    if bench_frames > 0 {
        // Pure inference + capture benchmark
        let t_inf0 = Instant::now();
        for _ in 0..bench_frames {
            let _ = detector.detect(&nchw_buf, mon_w as f32, mon_h as f32, initial_conf)?;
        }
        let inf_ms = t_inf0.elapsed().as_secs_f64() * 1000.0 / bench_frames as f64;

        let t_e2e0 = Instant::now();
        let mut grabbed = 0usize;
        for _ in 0..bench_frames {
            if capturer.grab_into_nchw(&mut nchw_buf, 1)? {
                grabbed += 1;
            }
            let _ = detector.detect(&nchw_buf, mon_w as f32, mon_h as f32, initial_conf)?;
        }
        let e2e_ms = t_e2e0.elapsed().as_secs_f64() * 1000.0 / bench_frames as f64;
        println!(
            "BENCH ({} frames): pure_cuda={:.2} ms ({:.1} FPS) | e2e_dxgi+lut+cuda={:.2} ms ({:.1} FPS, new_frames={})",
            bench_frames,
            inf_ms,
            1000.0 / inf_ms,
            e2e_ms,
            1000.0 / e2e_ms,
            grabbed
        );
        return Ok(());
    }

    let state = Arc::new(SharedState {
        enabled: AtomicBool::new(true),
        running: AtomicBool::new(true),
        threshold: Mutex::new(initial_conf),
        detections: Mutex::new(Vec::new()),
        fps: Mutex::new(0.0),
    });

    let worker_state = Arc::clone(&state);
    let worker = std::thread::spawn(move || {
        let mut fps_smooth = 0.0f32;
        while worker_state.running.load(Ordering::Relaxed) {
            if !worker_state.enabled.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(40));
                continue;
            }

            let t0 = Instant::now();
            match capturer.grab_into_nchw(&mut nchw_buf, 1) {
                Ok(_new_frame) => {
                    let thresh = *worker_state.threshold.lock().unwrap();
                    if let Ok(dets) = detector.detect(
                        &nchw_buf,
                        capturer.width as f32,
                        capturer.height as f32,
                        thresh,
                    ) {
                        let dt = t0.elapsed().as_secs_f32().max(1e-4);
                        let cur_fps = 1.0 / dt;
                        fps_smooth = if fps_smooth == 0.0 {
                            cur_fps
                        } else {
                            0.88 * fps_smooth + 0.12 * cur_fps
                        };
                        *worker_state.detections.lock().unwrap() = dets;
                        *worker_state.fps.lock().unwrap() = fps_smooth;
                    }
                }
                Err(_) => {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
    });

    println!(
        "\nNative Rust Direct2D Overlay ACTIVE ({}x{})!\n  [F8]      Toggle ON / OFF\n  [F6 / F7] Threshold -0.05 / +0.05\n  [F9]      Exit\n",
        mon_w, mon_h
    );

    run_overlay_loop(
        mon_w as i32,
        mon_h as i32,
        class_names,
        Arc::clone(&state),
        hide_hud,
        &backend_label,
    )?;
    state.running.store(false, Ordering::Relaxed);
    let _ = worker.join();
    println!("Rust overlay closed cleanly.");
    Ok(())
}
