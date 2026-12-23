use std::path::{Path, PathBuf};

use image::imageops::FilterType;
use image::DynamicImage;
use ort::value::Tensor;

use crate::engine::ocr::{SessionOptions, SessionPool};
use crate::error::{AppError, AppResult};

const INPUT_SIZE: usize = 416;
const STRIDES: [usize; 3] = [8, 16, 32];
pub const DEFAULT_SCORE_THRESHOLD: f32 = 0.1;
pub const DEFAULT_NMS_THRESHOLD: f32 = 0.45;

#[derive(Debug, Clone, Copy)]
struct Candidate {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32,
}

pub struct DetectionEngine {
    pool: SessionPool,
    model_path: PathBuf,
}

impl DetectionEngine {
    pub fn load(model_path: &Path, opts: SessionOptions) -> AppResult<Self> {
        let pool = SessionPool::load(model_path, opts)?;
        Ok(Self {
            pool,
            model_path: model_path.to_path_buf(),
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn pool_size(&self) -> usize {
        self.pool.pool_size()
    }

    /// Run YOLOX 416x416 object detection and return `[x1, y1, x2, y2]` bounding boxes.
    pub fn predict(
        &self,
        image: &DynamicImage,
        score_threshold: f32,
        nms_threshold: f32,
    ) -> AppResult<Vec<[i32; 4]>> {
        let score_thr = score_threshold.clamp(0.0, 1.0);
        let nms_thr = nms_threshold.clamp(0.0, 1.0);

        let orig_w = image.width();
        let orig_h = image.height();
        if orig_w == 0 || orig_h == 0 {
            return Err(AppError::Image("image has zero dimension".into()));
        }

        let (input_data, ratio) = preprocess_yolox(image);
        let tensor = Tensor::from_array(([1usize, 3, INPUT_SIZE, INPUT_SIZE], input_data))
            .map_err(|e| AppError::Model(format!("failed to create detection tensor: {e}")))?;

        let raw_candidates = self.pool.with_session(|session, input_name| {
            let outputs = session
                .run(ort::inputs![input_name => tensor])
                .map_err(|e| AppError::Model(format!("detection inference failed: {e}")))?;

            if outputs.len() == 0 {
                return Err(AppError::Model("detection model returned no outputs".into()));
            }

            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| AppError::Model(format!("failed to extract detection output: {e}")))?;

            let dims: &[i64] = shape;
            let (num_anchors, cols) = match dims {
                [1, n, c] if *n > 0 && *c >= 6 => (*n as usize, *c as usize),
                [n, c] if *n > 0 && *c >= 6 => (*n as usize, *c as usize),
                other => {
                    return Err(AppError::Model(format!(
                        "unexpected detection output shape: {other:?}"
                    )));
                }
            };

            Ok(decode_yolox_anchors(data, num_anchors, cols, ratio, score_thr))
        })?;

        let kept = nms(raw_candidates, nms_thr);
        let max_w = orig_w as i32;
        let max_h = orig_h as i32;

        let boxes = kept
            .into_iter()
            .map(|c| {
                let x1 = if c.x1 < 0.0 { 0 } else { (c.x1 as i32).min(max_w) };
                let y1 = if c.y1 < 0.0 { 0 } else { (c.y1 as i32).min(max_h) };
                let x2 = if c.x2 > orig_w as f32 {
                    max_w
                } else {
                    (c.x2 as i32).max(0)
                };
                let y2 = if c.y2 > orig_h as f32 {
                    max_h
                } else {
                    (c.y2 as i32).max(0)
                };
                [x1, y1, x2, y2]
            })
            .collect();

        Ok(boxes)
    }
}

/// YOLOX letterbox preprocessing matching `DetectionEngine.preproc`:
/// - BGR channel order (OpenCV `IMREAD_COLOR`)
/// - Bilinear resize keeping aspect ratio (`min(416/h, 416/w)`)
/// - Bottom-right padding with `114.0`
/// - Unnormalized float32 in CHW layout `[1, 3, 416, 416]`
fn preprocess_yolox(image: &DynamicImage) -> (Vec<f32>, f32) {
    let orig_w = image.width() as f64;
    let orig_h = image.height() as f64;
    let r = (INPUT_SIZE as f64 / orig_h).min(INPUT_SIZE as f64 / orig_w);
    let new_w = ((orig_w * r) as u32).clamp(1, INPUT_SIZE as u32);
    let new_h = ((orig_h * r) as u32).clamp(1, INPUT_SIZE as u32);

    let resized = image
        .resize_exact(new_w, new_h, FilterType::Triangle)
        .to_rgb8();

    let plane = INPUT_SIZE * INPUT_SIZE;
    let mut buf = vec![114.0f32; 3 * plane];

    for y in 0..new_h as usize {
        let row_offset = y * INPUT_SIZE;
        for x in 0..new_w as usize {
            let px = resized.get_pixel(x as u32, y as u32);
            let idx = row_offset + x;
            // BGR order matching cv2.imdecode(..., cv2.IMREAD_COLOR)
            buf[idx] = px[2] as f32;
            buf[plane + idx] = px[1] as f32;
            buf[2 * plane + idx] = px[0] as f32;
        }
    }

    (buf, r as f32)
}

fn decode_yolox_anchors(
    data: &[f32],
    num_anchors: usize,
    cols: usize,
    ratio: f32,
    score_thr: f32,
) -> Vec<Candidate> {
    let mut candidates = Vec::new();
    let mut anchor_idx = 0usize;

    for stride in STRIDES {
        let h_size = INPUT_SIZE / stride;
        let w_size = INPUT_SIZE / stride;
        let s = stride as f32;

        for gy in 0..h_size {
            for gx in 0..w_size {
                if anchor_idx >= num_anchors {
                    return candidates;
                }
                let base = anchor_idx * cols;
                anchor_idx += 1;

                let obj = data[base + 4];
                let mut best_cls = f32::NEG_INFINITY;
                for c in 5..cols {
                    let v = data[base + c];
                    if v > best_cls {
                        best_cls = v;
                    }
                }
                let score = obj * best_cls;
                if score <= score_thr {
                    continue;
                }

                let cx = (data[base] + gx as f32) * s;
                let cy = (data[base + 1] + gy as f32) * s;
                let w = data[base + 2].exp() * s;
                let h = data[base + 3].exp() * s;

                candidates.push(Candidate {
                    x1: (cx - w * 0.5) / ratio,
                    y1: (cy - h * 0.5) / ratio,
                    x2: (cx + w * 0.5) / ratio,
                    y2: (cy + h * 0.5) / ratio,
                    score,
                });
            }
        }
    }

    candidates
}

fn nms(mut candidates: Vec<Candidate>, nms_thr: f32) -> Vec<Candidate> {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut suppressed = vec![false; candidates.len()];
    let mut kept = Vec::new();

    for i in 0..candidates.len() {
        if suppressed[i] {
            continue;
        }
        let a = candidates[i];
        kept.push(a);
        let area_a = (a.x2 - a.x1 + 1.0).max(0.0) * (a.y2 - a.y1 + 1.0).max(0.0);

        for j in (i + 1)..candidates.len() {
            if suppressed[j] {
                continue;
            }
            let b = candidates[j];
            let xx1 = a.x1.max(b.x1);
            let yy1 = a.y1.max(b.y1);
            let xx2 = a.x2.min(b.x2);
            let yy2 = a.y2.min(b.y2);
            let w = (xx2 - xx1 + 1.0).max(0.0);
            let h = (yy2 - yy1 + 1.0).max(0.0);
            let inter = w * h;
            let area_b = (b.x2 - b.x1 + 1.0).max(0.0) * (b.y2 - b.y1 + 1.0).max(0.0);
            let denom = area_a + area_b - inter;
            let iou = if denom > 0.0 { inter / denom } else { 0.0 };
            if iou > nms_thr {
                suppressed[j] = true;
            }
        }
    }

    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_suppresses_overlapping_lower_score() {
        let cands = vec![
            Candidate { x1: 10.0, y1: 10.0, x2: 50.0, y2: 50.0, score: 0.9 },
            Candidate { x1: 12.0, y1: 12.0, x2: 51.0, y2: 51.0, score: 0.7 },
            Candidate { x1: 100.0, y1: 100.0, x2: 140.0, y2: 140.0, score: 0.6 },
        ];
        let kept = nms(cands, 0.45);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].score, 0.9);
        assert_eq!(kept[1].score, 0.6);
    }
}
