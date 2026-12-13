use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::Instant;

use anyhow::{Context, Result};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT, D2D_POINT_2F, D2D_RECT_F,
    D2D_SIZE_U,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1CreateFactory, ID2D1Factory, ID2D1HwndRenderTarget, ID2D1SolidColorBrush, D2D1_ELLIPSE,
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_HWND_RENDER_TARGET_PROPERTIES,
    D2D1_PRESENT_OPTIONS_NONE, D2D1_RENDER_TARGET_PROPERTIES,
};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, DWRITE_FACTORY_TYPE_SHARED,
    DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_BOLD,
};
use windows::Win32::Graphics::Dwm::DwmExtendFrameIntoClientArea;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Controls::MARGINS;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_F6, VK_F7, VK_F8, VK_F9,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, PeekMessageW, PostQuitMessage,
    RegisterClassW, ShowWindow, TranslateMessage, CS_HREDRAW, CS_VREDRAW, MSG, PM_REMOVE,
    SW_SHOWNOACTIVATE, WM_DESTROY, WM_QUIT, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP, WS_VISIBLE,
};
use windows::Win32::UI::WindowsAndMessaging::{SetLayeredWindowAttributes, LWA_ALPHA};

use crate::detector::Detection;

pub struct SharedState {
    pub enabled: AtomicBool,
    pub running: AtomicBool,
    pub threshold: Mutex<f32>,
    pub detections: Mutex<Vec<Detection>>,
    pub fps: Mutex<f32>,
}

fn class_color(cid: usize) -> D2D1_COLOR_F {
    let (r, g, b) = match cid {
        0 => (1.00, 0.23, 0.19),  // player -> bright red
        1 => (1.00, 0.58, 0.00),  // sleeper -> orange
        3 => (1.00, 0.84, 0.04),  // ore_node -> gold
        14 => (1.00, 0.18, 0.33), // turret_trap -> hot pink
        18 => (0.20, 0.68, 0.90), // barrel -> sky blue
        19 => (0.19, 0.82, 0.35), // loot_crate -> green
        21 => (0.75, 0.35, 0.95), // item_drop -> purple
        22 => (0.39, 0.82, 1.00), // vehicle -> cyan
        _ => {
            let h = ((cid as f32) * 0.61803398875) % 1.0;
            hsv_to_rgb(h, 0.78, 0.98)
        }
    };
    D2D1_COLOR_F { r, g, b, a: 1.0 }
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let i = (h * 6.0).floor() as i32;
    let f = h * 6.0 - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_DESTROY {
        PostQuitMessage(0);
        return LRESULT(0);
    }
    DefWindowProcW(hwnd, msg, wparam, lparam)
}

struct KeyEdge {
    f6: bool,
    f7: bool,
    f8: bool,
    f9: bool,
}

impl KeyEdge {
    fn new() -> Self {
        Self {
            f6: false,
            f7: false,
            f8: false,
            f9: false,
        }
    }
    fn pressed(vk: i32, prev: &mut bool) -> bool {
        let down = unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 };
        let edge = down && !*prev;
        *prev = down;
        edge
    }
}

pub fn run_overlay_loop(
    width: i32,
    height: i32,
    class_names: Vec<String>,
    state: Arc<SharedState>,
    hide_hud: bool,
    backend_label: &str,
) -> Result<()> {
    unsafe {
        let hinstance = GetModuleHandleW(None)?;
        let class_name = w!("RustAiDirect2DOverlay");

        let wc = WNDCLASSW {
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wnd_proc),
            hInstance: hinstance.into(),
            lpszClassName: class_name,
            ..Default::default()
        };
        RegisterClassW(&wc);

        let ex_style = WS_EX_TOPMOST
            | WS_EX_TRANSPARENT
            | WS_EX_LAYERED
            | WS_EX_TOOLWINDOW
            | WS_EX_NOACTIVATE;

        let hwnd = CreateWindowExW(
            ex_style,
            class_name,
            w!("Rust AI Native Overlay"),
            WS_POPUP | WS_VISIBLE,
            0,
            0,
            width,
            height,
            None,
            None,
            hinstance,
            None,
        )
        .context("CreateWindowExW failed")?;

        // Full per-pixel transparency with DWM composition + Direct2D premultiplied alpha
        SetLayeredWindowAttributes(hwnd, windows::Win32::Foundation::COLORREF(0), 255, LWA_ALPHA)?;
        let margins = MARGINS {
            cxLeftWidth: -1,
            cxRightWidth: -1,
            cyTopHeight: -1,
            cyBottomHeight: -1,
        };
        DwmExtendFrameIntoClientArea(hwnd, &margins)?;
        let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);

        // Initialize Direct2D & DirectWrite
        let d2d_factory: ID2D1Factory =
            D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)?;
        let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            ..Default::default()
        };
        let hwnd_props = D2D1_HWND_RENDER_TARGET_PROPERTIES {
            hwnd,
            pixelSize: D2D_SIZE_U {
                width: width as u32,
                height: height as u32,
            },
            presentOptions: D2D1_PRESENT_OPTIONS_NONE,
        };
        let rt: ID2D1HwndRenderTarget = d2d_factory.CreateHwndRenderTarget(&rt_props, &hwnd_props)?;

        let dw_factory: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)?;
        let label_fmt: IDWriteTextFormat = dw_factory.CreateTextFormat(
            w!("Segoe UI"),
            None,
            DWRITE_FONT_WEIGHT_BOLD,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL,
            13.0,
            w!("en-US"),
        )?;
        let hud_fmt: IDWriteTextFormat = dw_factory.CreateTextFormat(
            w!("Consolas"),
            None,
            DWRITE_FONT_WEIGHT_BOLD,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL,
            13.0,
            w!("en-US"),
        )?;

        let shadow_brush: ID2D1SolidColorBrush = rt.CreateSolidColorBrush(
            &D2D1_COLOR_F {
                r: 0.03,
                g: 0.03,
                b: 0.03,
                a: 0.92,
            },
            None,
        )?;
        let hud_bg_brush: ID2D1SolidColorBrush = rt.CreateSolidColorBrush(
            &D2D1_COLOR_F {
                r: 0.06,
                g: 0.06,
                b: 0.08,
                a: 0.78,
            },
            None,
        )?;
        let hud_text_brush: ID2D1SolidColorBrush = rt.CreateSolidColorBrush(
            &D2D1_COLOR_F {
                r: 0.94,
                g: 0.96,
                b: 0.98,
                a: 1.0,
            },
            None,
        )?;
        let off_brush: ID2D1SolidColorBrush = rt.CreateSolidColorBrush(
            &D2D1_COLOR_F {
                r: 1.0,
                g: 0.62,
                b: 0.05,
                a: 1.0,
            },
            None,
        )?;

        let class_brushes: Vec<ID2D1SolidColorBrush> = (0..class_names.len().max(26))
            .map(|c| rt.CreateSolidColorBrush(&class_color(c), None))
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut keys = KeyEdge::new();
        let mut flash_until = Instant::now() + std::time::Duration::from_secs(2);
        let mut msg = MSG::default();

        while state.running.load(Ordering::Relaxed) {
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                if msg.message == WM_QUIT {
                    state.running.store(false, Ordering::Relaxed);
                    break;
                }
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            if KeyEdge::pressed(VK_F9.0 as i32, &mut keys.f9) {
                state.running.store(false, Ordering::Relaxed);
                break;
            }
            if KeyEdge::pressed(VK_F8.0 as i32, &mut keys.f8) {
                let prev = state.enabled.load(Ordering::Relaxed);
                state.enabled.store(!prev, Ordering::Relaxed);
                flash_until = Instant::now() + std::time::Duration::from_millis(1800);
                if prev {
                    state.detections.lock().unwrap().clear();
                }
            }
            if KeyEdge::pressed(VK_F6.0 as i32, &mut keys.f6) {
                let mut t = state.threshold.lock().unwrap();
                *t = (*t - 0.05).max(0.10);
                flash_until = Instant::now() + std::time::Duration::from_millis(1800);
            }
            if KeyEdge::pressed(VK_F7.0 as i32, &mut keys.f7) {
                let mut t = state.threshold.lock().unwrap();
                *t = (*t + 0.05).min(0.90);
                flash_until = Instant::now() + std::time::Duration::from_millis(1800);
            }

            let enabled = state.enabled.load(Ordering::Relaxed);
            let dets = if enabled {
                state.detections.lock().unwrap().clone()
            } else {
                Vec::new()
            };
            let fps = *state.fps.lock().unwrap();
            let thresh = *state.threshold.lock().unwrap();

            rt.BeginDraw();
            rt.Clear(Some(&D2D1_COLOR_F {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.0,
            }));

            if enabled {
                for d in &dets {
                    let brush = &class_brushes[d.class_id.min(class_brushes.len() - 1)];
                    let pt = D2D_POINT_2F { x: d.cx, y: d.cy };

                    // Tiny dark outline + colored center dot (NO bounding box!)
                    rt.FillEllipse(
                        &D2D1_ELLIPSE {
                            point: pt,
                            radiusX: 4.3,
                            radiusY: 4.3,
                        },
                        &shadow_brush,
                    );
                    rt.FillEllipse(
                        &D2D1_ELLIPSE {
                            point: pt,
                            radiusX: 3.1,
                            radiusY: 3.1,
                        },
                        brush,
                    );

                    let cname = class_names
                        .get(d.class_id)
                        .map(|s| s.as_str())
                        .unwrap_or("obj");
                    let label = format!("{} {}%", cname, (d.conf * 100.0).round() as i32);
                    let wide: Vec<u16> = label.encode_utf16().collect();

                    let tx = d.cx + 7.5;
                    let ty = d.cy - 8.5;
                    let shadow_rect = D2D_RECT_F {
                        left: tx + 1.0,
                        top: ty + 1.0,
                        right: tx + 220.0,
                        bottom: ty + 22.0,
                    };
                    let text_rect = D2D_RECT_F {
                        left: tx,
                        top: ty,
                        right: tx + 220.0,
                        bottom: ty + 22.0,
                    };
                    rt.DrawText(
                        &wide,
                        &label_fmt,
                        &shadow_rect,
                        &shadow_brush,
                        Default::default(),
                        Default::default(),
                    );
                    rt.DrawText(
                        &wide,
                        &label_fmt,
                        &text_rect,
                        brush,
                        Default::default(),
                        Default::default(),
                    );
                }

                if !hide_hud {
                    let hud = format!(
                        "RUST NATIVE RF-DETR ({}) | {:3.0} FPS | {:2} obj | conf>={:.2} | [F8] Kapat  [F6/F7] Esik  [F9] Cikis",
                        backend_label,
                        fps,
                        dets.len(),
                        thresh
                    );
                    let wide: Vec<u16> = hud.encode_utf16().collect();
                    let bg = D2D_RECT_F {
                        left: 10.0,
                        top: 8.0,
                        right: 720.0,
                        bottom: 32.0,
                    };
                    rt.FillRectangle(&bg, &hud_bg_brush);
                    let tr = D2D_RECT_F {
                        left: 18.0,
                        top: 11.0,
                        right: 715.0,
                        bottom: 31.0,
                    };
                    rt.DrawText(
                        &wide,
                        &hud_fmt,
                        &tr,
                        &hud_text_brush,
                        Default::default(),
                        Default::default(),
                    );
                }
            } else if Instant::now() < flash_until {
                let wide: Vec<u16> = "[F8] OVERLAY KAPALI".encode_utf16().collect();
                let bg = D2D_RECT_F {
                    left: 10.0,
                    top: 8.0,
                    right: 215.0,
                    bottom: 32.0,
                };
                rt.FillRectangle(&bg, &hud_bg_brush);
                let tr = D2D_RECT_F {
                    left: 18.0,
                    top: 11.0,
                    right: 210.0,
                    bottom: 31.0,
                };
                rt.DrawText(
                    &wide,
                    &hud_fmt,
                    &tr,
                    &off_brush,
                    Default::default(),
                    Default::default(),
                );
            }

            let _ = rt.EndDraw(None, None);
            // D2D1_PRESENT_OPTIONS_NONE already syncs smoothly to monitor VSync (144 Hz) when active
            if !enabled {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
        }

        let _ = RECT::default();
        let _ = PCWSTR::null();
    }
    Ok(())
}
