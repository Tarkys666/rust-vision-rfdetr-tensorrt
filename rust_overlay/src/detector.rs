use std::path::Path;

use anyhow::{Context, Result};
use ort::execution_providers::{CUDAExecutionProvider, TensorRTExecutionProvider};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

#[derive(Clone, Debug)]
pub struct Detection {
    pub cx: f32,
    pub cy: f32,
    pub class_id: usize,
    pub conf: f32,
}

pub struct RfDetrDetector {
    session: Session,
    num_classes: usize,
    pub input_size: usize,
    pub backend_label: String,
}

impl RfDetrDetector {
    fn infer_input_size(session: &Session) -> usize {
        if let Some(inp) = session.inputs.first() {
            if let Some(shape) = inp.input_type.tensor_shape() {
                if shape.len() >= 4 && shape[2] > 0 {
                    return shape[2] as usize;
                }
            }
        }
        512
    }

    pub fn new(onnx_path: &Path, num_classes: usize, use_trt: bool) -> Result<Self> {
        if use_trt {
            let cache_dir = onnx_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("trt_cache");
            let _ = std::fs::create_dir_all(&cache_dir);
            let cache_str = cache_dir.to_string_lossy().to_string();

            let trt = TensorRTExecutionProvider::default()
                .with_fp16(true)
                .with_layer_norm_fp32_fallback(true)
                .with_engine_cache(true)
                .with_engine_cache_path(&cache_str)
                .with_timing_cache(true)
                .with_timing_cache_path(&cache_str)
                .with_builder_optimization_level(3)
                .build()
                .error_on_failure();

            let cuda = CUDAExecutionProvider::default().build();

            let session = Session::builder()?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_execution_providers([trt, cuda])?
                .commit_from_file(onnx_path)
                .with_context(|| {
                    format!(
                        "Failed to load ONNX model with TensorRT FP16 EP: {}",
                        onnx_path.display()
                    )
                })?;

            let input_size = Self::infer_input_size(&session);
            return Ok(Self {
                session,
                num_classes,
                input_size,
                backend_label: format!("TRT FP16 {}px", input_size),
            });
        }

        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_execution_providers([CUDAExecutionProvider::default().build().error_on_failure()])?
            .commit_from_file(onnx_path)
            .with_context(|| {
                format!(
                    "Failed to load ONNX model with CUDA EP: {}",
                    onnx_path.display()
                )
            })?;

        let input_size = Self::infer_input_size(&session);
        Ok(Self {
            session,
            num_classes,
            input_size,
            backend_label: format!("CUDA {}px", input_size),
        })
    }

    /// Runs RF-DETR on TensorRT/CUDA and returns deduplicated center dots (cx, cy, class_id, conf).
    pub fn detect(
        &mut self,
        nchw_buf: &[f32],
        screen_w: f32,
        screen_h: f32,
        threshold: f32,
    ) -> Result<Vec<Detection>> {
        let n = self.input_size;
        let input = TensorRef::from_array_view(([1usize, 3, n, n], nchw_buf))?;
        let outputs = self.session.run(ort::inputs!["input" => input])?;

        let (dets_shape, dets_data) = outputs["dets"].try_extract_tensor::<f32>()?;
        let (lbl_shape, lbl_data) = outputs["labels"].try_extract_tensor::<f32>()?;

        let num_queries = dets_shape[1] as usize;
        let num_logits = lbl_shape[2] as usize;
        let valid_classes = self.num_classes.min(num_logits);

        // Precompute logit threshold: sigmoid(x) >= t  <=>  x >= ln(t / (1 - t))
        let t_clamped = threshold.clamp(0.001, 0.999);
        let logit_thresh = (t_clamped / (1.0 - t_clamped)).ln();

        let mut raw = Vec::with_capacity(32);
        for q in 0..num_queries {
            let l_base = q * num_logits;
            let mut best_c = 0usize;
            let mut best_logit = f32::NEG_INFINITY;
            for c in 0..valid_classes {
                let v = unsafe { *lbl_data.get_unchecked(l_base + c) };
                if v > best_logit {
                    best_logit = v;
                    best_c = c;
                }
            }
            if best_logit < logit_thresh {
                continue;
            }
            let conf = 1.0 / (1.0 + (-best_logit).exp());
            let d_base = q * 4;
            let cx_n = unsafe { *dets_data.get_unchecked(d_base) };
            let cy_n = unsafe { *dets_data.get_unchecked(d_base + 1) };
            raw.push(Detection {
                cx: cx_n * screen_w,
                cy: cy_n * screen_h,
                class_id: best_c,
                conf,
            });
        }

        // Light same-class proximity deduplication (removes double dots within 18px on the same object)
        raw.sort_by(|a, b| b.conf.total_cmp(&a.conf));
        let mut results: Vec<Detection> = Vec::with_capacity(raw.len());
        const MIN_DIST_SQ: f32 = 18.0 * 18.0;
        for d in raw {
            let dup = results.iter().any(|k| {
                k.class_id == d.class_id
                    && (k.cx - d.cx) * (k.cx - d.cx) + (k.cy - d.cy) * (k.cy - d.cy) < MIN_DIST_SQ
            });
            if !dup {
                results.push(d);
            }
        }
        Ok(results)
    }
}
