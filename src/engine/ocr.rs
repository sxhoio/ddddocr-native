use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use image::imageops::FilterType;
use image::DynamicImage;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde::Serialize;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

fn ort_environment() -> AppResult<&'static Environment> {
    match ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("ddddocr-api")
            .build()
            .map_err(|e| format!("failed to initialize ONNX Runtime environment: {e}"))
    }) {
        Ok(env) => Ok(env),
        Err(msg) => Err(AppError::Model(msg.clone())),
    }
}

use crate::engine::charset::{Charset, CharsetRangeSpec, CustomCharsetFile, ResolvedCharsetRange};
use crate::engine::color_filter::{apply_color_filter, resolve_hsv_ranges, CustomColorRanges};
use crate::engine::image_util::{png_rgba_white_bg, to_luma_pil};
use crate::error::{AppError, AppResult};

#[derive(Debug, Clone, Copy)]
pub struct SessionOptions {
    pub intra_threads: usize,
    pub inter_threads: usize,
    pub pool_size: usize,
}

/// Thread-safe round-robin pool of ONNX Runtime sessions for a single model.
pub struct SessionPool {
    sessions: Vec<Mutex<Session>>,
    input_name: String,
    cursor: AtomicUsize,
}

impl SessionPool {
    pub fn load(model_path: &Path, opts: SessionOptions) -> AppResult<Self> {
        if !model_path.exists() {
            return Err(AppError::Model(format!(
                "model file not found: {}",
                model_path.display()
            )));
        }
        let count = opts.pool_size.max(1);
        let mut sessions = Vec::with_capacity(count);
        let mut input_name = String::new();

        let env = ort_environment()?;
        for i in 0..count {
            let mut builder = Session::builder(env)
                .map_err(|e| AppError::Model(format!("failed to create ORT session builder: {e}")))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| AppError::Model(format!("failed to set ORT optimization level: {e}")))?;

            if opts.intra_threads > 0 {
                builder = builder
                    .with_intra_threads(opts.intra_threads)
                    .map_err(|e| AppError::Model(format!("failed to set intra_threads: {e}")))?;
            }
            if opts.inter_threads > 0 {
                builder = builder
                    .with_inter_threads(opts.inter_threads)
                    .map_err(|e| AppError::Model(format!("failed to set inter_threads: {e}")))?;
            }

            let session = builder.commit_from_file(model_path).map_err(|e| {
                AppError::Model(format!(
                    "failed to load ONNX model {}: {e}",
                    model_path.display()
                ))
            })?;

            if i == 0 {
                input_name = session
                    .inputs()
                    .first()
                    .ok_or_else(|| {
                        AppError::Model(format!(
                            "ONNX model {} has no inputs",
                            model_path.display()
                        ))
                    })?
                    .name()
                    .to_string();
            }

            sessions.push(Mutex::new(session));
        }

        Ok(Self {
            sessions,
            input_name,
            cursor: AtomicUsize::new(0),
        })
    }

    pub fn pool_size(&self) -> usize {
        self.sessions.len()
    }

    pub fn with_session<F, R>(&self, f: F) -> AppResult<R>
    where
        F: FnOnce(&mut Session, &str) -> AppResult<R>,
    {
        let n = self.sessions.len();
        let start = self.cursor.fetch_add(1, Ordering::Relaxed) % n;

        // Prefer an uncontended session slot when pool_size > 1.
        if n > 1 {
            for offset in 0..n {
                let idx = (start + offset) % n;
                if let Ok(mut guard) = self.sessions[idx].try_lock() {
                    return f(&mut guard, &self.input_name);
                }
            }
        }

        let mut guard = self.sessions[start]
            .lock()
            .map_err(|_| AppError::Internal("ONNX session mutex poisoned".into()))?;
        f(&mut guard, &self.input_name)
    }
}

#[derive(Debug, Clone)]
enum OcrMode {
    BuiltIn { norm_zero_one: bool },
    Custom { word: bool, image: [i32; 2], channel: u32 },
}

#[derive(Debug, Clone, Default)]
pub struct OcrOptions<'a> {
    pub png_fix: bool,
    pub probability: bool,
    pub colors: &'a [String],
    pub custom_color_ranges: Option<&'a CustomColorRanges>,
    pub charset_range: Option<&'a CharsetRangeSpec>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum OcrOutput {
    Text(String),
    Probability(OcrProbabilityOutput),
}

#[derive(Debug, Clone, Serialize)]
pub struct OcrProbabilityOutput {
    pub text: String,
    pub confidence: f32,
    pub charsets: Vec<String>,
    pub probability: Vec<Vec<f32>>,
}

pub struct OcrEngine {
    pool: SessionPool,
    charset: Charset,
    mode: OcrMode,
    model_path: PathBuf,
    kind_label: &'static str,
}

impl OcrEngine {
    pub fn load_builtin(
        model_path: &Path,
        beta: bool,
        norm_zero_one: bool,
        opts: SessionOptions,
    ) -> AppResult<Self> {
        let charset = if beta {
            Charset::beta_default()?
        } else {
            Charset::old_default()?
        };
        let pool = SessionPool::load(model_path, opts)?;
        Ok(Self {
            pool,
            charset,
            mode: OcrMode::BuiltIn { norm_zero_one },
            model_path: model_path.to_path_buf(),
            kind_label: if beta { "beta" } else { "default" },
        })
    }

    pub fn load_custom(
        model_path: &Path,
        charset_path: &Path,
        opts: SessionOptions,
    ) -> AppResult<Self> {
        let info = CustomCharsetFile::load(charset_path)?;
        let charset = Charset::from_tokens(info.charset);
        let pool = SessionPool::load(model_path, opts)?;
        Ok(Self {
            pool,
            charset,
            mode: OcrMode::Custom {
                word: info.word,
                image: info.image,
                channel: info.channel,
            },
            model_path: model_path.to_path_buf(),
            kind_label: "custom",
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn charset_len(&self) -> usize {
        self.charset.len()
    }

    pub fn pool_size(&self) -> usize {
        self.pool.pool_size()
    }

    pub fn kind_label(&self) -> &'static str {
        self.kind_label
    }

    pub fn is_custom(&self) -> bool {
        matches!(self.mode, OcrMode::Custom { .. })
    }

    pub fn validate_range(&self, spec: &CharsetRangeSpec) -> AppResult<()> {
        self.charset.resolve_range(spec).map(|_| ())
    }

    pub fn predict(&self, image: &DynamicImage, opts: &OcrOptions<'_>) -> AppResult<OcrOutput> {
        let hsv_ranges = resolve_hsv_ranges(opts.colors, opts.custom_color_ranges)?;
        let resolved_range = match opts.charset_range {
            Some(spec) => Some(self.charset.resolve_range(spec)?),
            None => None,
        };

        let mut working = if opts.png_fix && image.color().has_alpha() {
            png_rgba_white_bg(image)
        } else {
            image.clone()
        };

        if !hsv_ranges.is_empty() {
            working = apply_color_filter(&working, &hsv_ranges);
        }

        let (shape, tensor_data) = self.preprocess(&working)?;
        let input_tensor = Tensor::from_array((shape, tensor_data))
            .map_err(|e| AppError::Model(format!("failed to create OCR input tensor: {e}")))?;

        let want_prob = opts.probability && !self.is_custom();

        self.pool.with_session(|session, input_name| {
            let outputs = session
                .run(ort::inputs![input_name => input_tensor])
                .map_err(|e| AppError::Model(format!("OCR inference failed: {e}")))?;

            if outputs.len() == 0 {
                return Err(AppError::Model("OCR model returned no outputs".into()));
            }

            if let OcrMode::Custom { word: true, .. } = self.mode {
                let target_out = if outputs.len() > 1 {
                    &outputs[1]
                } else {
                    &outputs[0]
                };
                if let Ok((_, ids)) = target_out.try_extract_tensor::<i64>() {
                    let text: String = ids
                        .iter()
                        .filter_map(|&id| usize::try_from(id).ok())
                        .filter_map(|idx| self.charset.get(idx))
                        .collect();
                    return Ok(OcrOutput::Text(text));
                }
            }

            // Try float32 logits first (all built-in models and logits-based custom models).
            if let Ok((out_shape, data)) = outputs[0].try_extract_tensor::<f32>() {
                let dims: Vec<usize> = out_shape
                    .iter()
                    .map(|&d| {
                        usize::try_from(d).map_err(|_| {
                            AppError::Model(format!("negative output dimension {d} in OCR output"))
                        })
                    })
                    .collect::<AppResult<Vec<_>>>()?;

                let (seq_len, num_classes) = normalize_logit_shape(&dims)?;
                if data.len() < seq_len * num_classes {
                    return Err(AppError::Model(format!(
                        "OCR output buffer length {} smaller than {}x{}",
                        data.len(),
                        seq_len,
                        num_classes
                    )));
                }

                return if want_prob {
                    Ok(OcrOutput::Probability(self.decode_probabilities(
                        data,
                        seq_len,
                        num_classes,
                        resolved_range.as_ref(),
                    )))
                } else {
                    Ok(OcrOutput::Text(self.decode_text(
                        data,
                        seq_len,
                        num_classes,
                        resolved_range.as_ref(),
                    )))
                };
            }

            // Fallback for custom dddd_trainer models with embedded argmax returning i64/i32 indices.
            if let Ok((_, ids)) = outputs[0].try_extract_tensor::<i64>() {
                let text = self.ctc_decode_ids(
                    ids.iter().filter_map(|&v| usize::try_from(v).ok()),
                    resolved_range.as_ref(),
                );
                return Ok(OcrOutput::Text(text));
            }
            if let Ok((_, ids)) = outputs[0].try_extract_tensor::<i32>() {
                let text = self.ctc_decode_ids(
                    ids.iter().filter_map(|&v| usize::try_from(v).ok()),
                    resolved_range.as_ref(),
                );
                return Ok(OcrOutput::Text(text));
            }

            Err(AppError::Model(
                "unsupported OCR model output tensor dtype (expected f32, i64, or i32)".into(),
            ))
        })
    }

    fn preprocess(&self, img: &DynamicImage) -> AppResult<([usize; 4], Vec<f32>)> {
        let (orig_w, orig_h) = (img.width(), img.height());
        if orig_w == 0 || orig_h == 0 {
            return Err(AppError::Image("image has zero dimension".into()));
        }

        match self.mode {
            OcrMode::BuiltIn { norm_zero_one } => {
                let target_h = 64u32;
                let target_w = ((orig_w as f64) * (target_h as f64 / orig_h as f64))
                    .floor()
                    .max(1.0) as u32;
                let resized = img.resize_exact(target_w, target_h, FilterType::Lanczos3);
                let gray = to_luma_pil(&resized);
                let mut data = Vec::with_capacity((target_w * target_h) as usize);
                if norm_zero_one {
                    for p in gray.as_raw() {
                        data.push(*p as f32 / 255.0);
                    }
                } else {
                    // Canonical ddddocr normalization: (x / 255.0 - 0.5) / 0.5
                    for p in gray.as_raw() {
                        data.push((*p as f32 / 255.0 - 0.5) * 2.0);
                    }
                }
                Ok(([1, 1, target_h as usize, target_w as usize], data))
            }
            OcrMode::Custom {
                word,
                image: dims,
                channel,
            } => {
                let (target_w, target_h) = if dims[0] == -1 {
                    let h = dims[1] as u32;
                    if word {
                        (h, h)
                    } else {
                        let w = ((orig_w as f64) * (h as f64 / orig_h as f64))
                            .floor()
                            .max(1.0) as u32;
                        (w, h)
                    }
                } else {
                    (dims[0] as u32, dims[1] as u32)
                };

                let resized = img.resize_exact(target_w, target_h, FilterType::Lanczos3);
                if channel == 1 {
                    let gray = to_luma_pil(&resized);
                    let mut data = Vec::with_capacity((target_w * target_h) as usize);
                    for p in gray.as_raw() {
                        data.push((*p as f32 / 255.0 - 0.456) / 0.224);
                    }
                    Ok(([1, 1, target_h as usize, target_w as usize], data))
                } else {
                    let rgb = resized.to_rgb8();
                    let hw = (target_w * target_h) as usize;
                    let mut data = vec![0.0f32; 3 * hw];
                    let mean = [0.485f32, 0.456, 0.406];
                    let std = [0.229f32, 0.224, 0.225];
                    for (i, px) in rgb.pixels().enumerate() {
                        data[i] = (px[0] as f32 / 255.0 - mean[0]) / std[0];
                        data[hw + i] = (px[1] as f32 / 255.0 - mean[1]) / std[1];
                        data[2 * hw + i] = (px[2] as f32 / 255.0 - mean[2]) / std[2];
                    }
                    Ok(([1, 3, target_h as usize, target_w as usize], data))
                }
            }
        }
    }

    fn decode_text(
        &self,
        logits: &[f32],
        seq_len: usize,
        num_classes: usize,
        range: Option<&ResolvedCharsetRange>,
    ) -> String {
        let mut result = String::new();
        let mut last_idx: usize = 0;

        for t in 0..seq_len {
            let row = &logits[t * num_classes..(t + 1) * num_classes];
            let best_idx = match range {
                Some(r) => argmax_subset(row, &r.valid_indices),
                None => argmax_slice(row),
            };
            if best_idx != last_idx {
                last_idx = best_idx;
                if best_idx != 0 {
                    if let Some(tok) = self.charset.get(best_idx) {
                        result.push_str(tok);
                    }
                }
            }
        }
        result
    }

    fn decode_probabilities(
        &self,
        logits: &[f32],
        seq_len: usize,
        num_classes: usize,
        range: Option<&ResolvedCharsetRange>,
    ) -> OcrProbabilityOutput {
        let mut text = String::new();
        let mut last_idx: usize = 0;
        let mut char_confs: Vec<f32> = Vec::new();
        let mut all_max_confs: Vec<f32> = Vec::with_capacity(seq_len);
        let mut probs_out: Vec<Vec<f32>> = Vec::with_capacity(seq_len);

        let mut row_probs = vec![0.0f32; num_classes];

        for t in 0..seq_len {
            let row = &logits[t * num_classes..(t + 1) * num_classes];
            softmax_into(row, &mut row_probs);

            let (best_idx, best_prob) = match range {
                Some(r) => {
                    let mut bi = r.valid_indices[0];
                    let mut bp = f32::NEG_INFINITY;
                    let mut sub = Vec::with_capacity(r.valid_indices.len());
                    for &idx in &r.valid_indices {
                        let p = if idx < num_classes { row_probs[idx] } else { 0.0 };
                        if p > bp {
                            bp = p;
                            bi = idx;
                        }
                        sub.push(p);
                    }
                    probs_out.push(sub);
                    (bi, if bp.is_finite() { bp } else { 0.0 })
                }
                None => {
                    let bi = argmax_slice(&row_probs);
                    let bp = row_probs.get(bi).copied().unwrap_or(0.0);
                    probs_out.push(row_probs.clone());
                    (bi, bp)
                }
            };

            all_max_confs.push(best_prob);
            if best_idx != last_idx {
                last_idx = best_idx;
                if best_idx != 0 {
                    if let Some(tok) = self.charset.get(best_idx) {
                        text.push_str(tok);
                        char_confs.push(best_prob);
                    }
                }
            }
        }

        let confidence = if !char_confs.is_empty() {
            char_confs.iter().sum::<f32>() / char_confs.len() as f32
        } else if !all_max_confs.is_empty() {
            all_max_confs.iter().sum::<f32>() / all_max_confs.len() as f32
        } else {
            0.0
        };

        let charsets = match range {
            Some(r) => r.tokens.clone(),
            None => self.charset.tokens().to_vec(),
        };

        OcrProbabilityOutput {
            text,
            confidence,
            charsets,
            probability: probs_out,
        }
    }

    fn ctc_decode_ids<I>(&self, ids: I, range: Option<&ResolvedCharsetRange>) -> String
    where
        I: Iterator<Item = usize>,
    {
        let mut out = String::new();
        let mut last_idx = 0usize;
        for idx in ids {
            if idx != last_idx {
                last_idx = idx;
                if idx != 0 {
                    if let Some(r) = range {
                        if !r.valid_indices.contains(&idx) {
                            continue;
                        }
                    }
                    if let Some(tok) = self.charset.get(idx) {
                        out.push_str(tok);
                    }
                }
            }
        }
        out
    }
}

fn normalize_logit_shape(dims: &[usize]) -> AppResult<(usize, usize)> {
    match dims {
        // Common built-in shape: (seq_len, 1, num_classes) or (1, seq_len, num_classes)
        [s, 1, c] => Ok((*s, *c)),
        [1, s, c] => Ok((*s, *c)),
        [_, s, c] => Ok((*s, *c)),
        [s, c] => Ok((*s, *c)),
        [c] => Ok((1, *c)),
        other => Err(AppError::Model(format!(
            "unexpected OCR output tensor shape: {other:?}"
        ))),
    }
}

#[inline]
fn argmax_slice(row: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

#[inline]
fn argmax_subset(row: &[f32], indices: &[usize]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for &idx in indices {
        if let Some(&v) = row.get(idx) {
            if v > best_val {
                best_val = v;
                best_idx = idx;
            }
        }
    }
    best_idx
}

fn softmax_into(logits: &[f32], out: &mut [f32]) {
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for (dst, &v) in out.iter_mut().zip(logits.iter()) {
        let e = ((v - max_val) as f64).exp();
        *dst = e as f32;
        sum += e;
    }
    if sum > 0.0 {
        let inv = (1.0 / sum) as f32;
        for dst in out.iter_mut() {
            *dst *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let logits = [1.0f32, 2.0, 3.0, -5.0];
        let mut out = [0.0f32; 4];
        softmax_into(&logits, &mut out);
        let sum: f32 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(out[2] > out[1] && out[1] > out[0] && out[0] > out[3]);
    }

    #[test]
    fn argmax_subset_picks_allowed_class() {
        // Class 1 has highest global logit, but only {0, 2, 3} are allowed -> picks 2.
        let logits = [0.1f32, 9.9, 5.2, 1.3];
        assert_eq!(argmax_subset(&logits, &[0, 2, 3]), 2);
    }
}
