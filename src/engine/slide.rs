use image::{DynamicImage, GenericImageView, GrayImage};
use imageproc::edges::canny;
use serde::Serialize;

use crate::engine::image_util::to_luma_pil;
use crate::error::{AppError, AppResult};

pub const DEFAULT_COMPARISON_THRESHOLD: u8 = 80;

#[derive(Debug, Clone, Serialize)]
pub struct SlideMatchResult {
    /// Horizontal offset cropped from transparent slider image (0 if `simple_target` or no alpha crop)
    pub target_x: u32,
    /// Vertical offset cropped from transparent slider image (0 if `simple_target` or no alpha crop)
    pub target_y: u32,
    /// Matched bounding box `[x1, y1, x2, y2]` on the background image
    pub target: [u32; 4],
    /// Normalized cross-correlation confidence in `[-1.0, 1.0]`
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SlideComparisonResult {
    /// Gap top-left coordinates `[x, y]` matching canonical ddddocr `slide_comparison`
    pub target: [u32; 2],
    pub target_x: u32,
    pub target_y: u32,
}

/// Crop the tight opaque bounding box (`alpha > 0`) from an RGBA slider image.
/// Returns `None` when the image has no alpha channel, is fully opaque, or has no opaque pixels.
fn crop_opaque_target(img: &DynamicImage) -> Option<(DynamicImage, u32, u32)> {
    if !img.color().has_alpha() {
        return None;
    }
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut has_transparent = false;
    let mut has_opaque = false;

    for y in 0..h {
        for x in 0..w {
            let a = rgba.get_pixel(x, y)[3];
            if a == 0 {
                has_transparent = true;
            } else {
                has_opaque = true;
                if x < min_x {
                    min_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if x > max_x {
                    max_x = x;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
    }

    if !has_transparent || !has_opaque {
        return None;
    }

    let crop_w = max_x - min_x + 1;
    let crop_h = max_y - min_y + 1;
    if crop_w == 0 || crop_h == 0 || (crop_w == w && crop_h == h) {
        return None;
    }

    let cropped = img.view(min_x, min_y, crop_w, crop_h).to_image();
    Some((DynamicImage::ImageRgba8(cropped), min_x, min_y))
}

/// Edge-based slider matching (`Canny` + exact `TM_CCOEFF_NORMED`), matching canonical `ddddocr`.
pub fn slide_match(
    target_img: &DynamicImage,
    background_img: &DynamicImage,
    simple_target: bool,
) -> AppResult<SlideMatchResult> {
    let (cropped_target, target_x, target_y) = if !simple_target {
        match crop_opaque_target(target_img) {
            Some(cropped) => cropped,
            None => (target_img.clone(), 0, 0),
        }
    } else {
        (target_img.clone(), 0, 0)
    };

    let (tw, th) = (cropped_target.width(), cropped_target.height());
    let (bw, bh) = (background_img.width(), background_img.height());
    if tw == 0 || th == 0 || bw == 0 || bh == 0 {
        return Err(AppError::Image("slide image has zero dimension".into()));
    }
    if tw > bw || th > bh {
        return Err(AppError::BadRequest(format!(
            "target image ({tw}x{th}) is larger than background image ({bw}x{bh})"
        )));
    }

    let target_gray = to_luma_pil(&cropped_target);
    let bg_gray = to_luma_pil(background_img);

    // imageproc::edges::canny uses Gaussian blur (sigma=1.4) + Sobel L2 norm;
    // thresholds (50, 120) correspond closely to OpenCV L1 Canny (100, 200).
    let target_edges = canny(&target_gray, 50.0, 120.0);
    let bg_edges = canny(&bg_gray, 50.0, 120.0);

    let has_edges = target_edges.as_raw().iter().any(|&v| v > 0)
        && bg_edges.as_raw().iter().any(|&v| v > 0);

    let (best_x, best_y, confidence) = if has_edges {
        match_template_ccoeff_normed(&bg_edges, &target_edges)
    } else {
        match_template_ccoeff_normed(&bg_gray, &target_gray)
    };

    Ok(SlideMatchResult {
        target_x,
        target_y,
        target: [best_x, best_y, best_x + tw, best_y + th],
        confidence,
    })
}

/// Exact OpenCV `TM_CCOEFF_NORMED` (zero-mean normalized cross-correlation)
/// accelerated with f64 integral images for O(1) background window mean & variance.
fn match_template_ccoeff_normed(bg: &GrayImage, tpl: &GrayImage) -> (u32, u32, f32) {
    let bw = bg.width() as usize;
    let bh = bg.height() as usize;
    let tw = tpl.width() as usize;
    let th = tpl.height() as usize;
    let n = (tw * th) as f64;

    let tpl_raw = tpl.as_raw();
    let tpl_sum: f64 = tpl_raw.iter().map(|&v| v as f64).sum();
    let tpl_mean = tpl_sum / n;

    let mut tpl_zero = Vec::with_capacity(tw * th);
    let mut tpl_var = 0.0f64;
    for &v in tpl_raw {
        let d = v as f64 - tpl_mean;
        tpl_zero.push(d);
        tpl_var += d * d;
    }

    if tpl_var <= 1e-12 {
        return (0, 0, 0.0);
    }

    // Integral images of background sum and sum-of-squares with 1-pixel zero border.
    let stride = bw + 1;
    let mut sat = vec![0.0f64; (bh + 1) * stride];
    let mut sat_sq = vec![0.0f64; (bh + 1) * stride];
    let bg_raw = bg.as_raw();

    for y in 0..bh {
        let mut row_sum = 0.0f64;
        let mut row_sq = 0.0f64;
        let bg_row = y * bw;
        let cur_row = (y + 1) * stride;
        let prev_row = y * stride;
        for x in 0..bw {
            let v = bg_raw[bg_row + x] as f64;
            row_sum += v;
            row_sq += v * v;
            sat[cur_row + x + 1] = sat[prev_row + x + 1] + row_sum;
            sat_sq[cur_row + x + 1] = sat_sq[prev_row + x + 1] + row_sq;
        }
    }

    let out_w = bw - tw + 1;
    let out_h = bh - th + 1;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_x = 0usize;
    let mut best_y = 0usize;

    for oy in 0..out_h {
        let r0 = oy * stride;
        let r1 = (oy + th) * stride;
        for ox in 0..out_w {
            let win_sum = sat[r1 + ox + tw] - sat[r0 + ox + tw] - sat[r1 + ox] + sat[r0 + ox];
            let win_sq =
                sat_sq[r1 + ox + tw] - sat_sq[r0 + ox + tw] - sat_sq[r1 + ox] + sat_sq[r0 + ox];
            let win_var = (win_sq - (win_sum * win_sum) / n).max(0.0);
            if win_var <= 1e-12 {
                continue;
            }

            // Since sum(tpl_zero) == 0, sum((bg - bg_mean) * tpl_zero) == sum(bg * tpl_zero).
            let mut cross = 0.0f64;
            for ty in 0..th {
                let bg_slice = &bg_raw[(oy + ty) * bw + ox..(oy + ty) * bw + ox + tw];
                let tpl_slice = &tpl_zero[ty * tw..(ty + 1) * tw];
                for (&bv, &tv) in bg_slice.iter().zip(tpl_slice.iter()) {
                    cross += (bv as f64) * tv;
                }
            }

            let denom = (tpl_var * win_var).sqrt();
            let score = if denom > 1e-12 { cross / denom } else { 0.0 };
            if score > best_score {
                best_score = score;
                best_x = ox;
                best_y = oy;
            }
        }
    }

    if !best_score.is_finite() {
        best_score = 0.0;
    }

    (
        best_x as u32,
        best_y as u32,
        best_score.clamp(-1.0, 1.0) as f32,
    )
}

/// Image difference comparison for gap-on-full-background slider captchas,
/// matching canonical `ddddocr` `slide_comparison` (RGB absdiff > threshold, column scan >= 5 px).
pub fn slide_comparison(
    target_img: &DynamicImage,
    background_img: &DynamicImage,
    threshold: u8,
) -> AppResult<SlideComparisonResult> {
    let target = target_img.to_rgb8();
    let background = background_img.to_rgb8();

    if target.dimensions() != background.dimensions() {
        return Err(AppError::BadRequest(format!(
            "target ({}x{}) and background ({}x{}) must have identical dimensions for slide_comparison",
            target.width(),
            target.height(),
            background.width(),
            background.height()
        )));
    }

    let (w, h) = target.dimensions();
    let mut start_x = 0u32;
    let mut start_y = 0u32;

    for x in 0..w {
        let mut count = 0u32;
        for y in 0..h {
            let tp = target.get_pixel(x, y);
            let bp = background.get_pixel(x, y);
            let dr = tp[0].abs_diff(bp[0]);
            let dg = tp[1].abs_diff(bp[1]);
            let db = tp[2].abs_diff(bp[2]);
            if dr > threshold || dg > threshold || db > threshold {
                count += 1;
            }
            if count >= 5 && start_y == 0 {
                start_y = y.saturating_sub(5);
            }
        }
        if count >= 5 {
            start_x = (x + 2).min(w.saturating_sub(1));
            break;
        }
    }

    Ok(SlideComparisonResult {
        target: [start_x, start_y],
        target_x: start_x,
        target_y: start_y,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage, Rgba, RgbaImage};

    #[test]
    fn slide_match_finds_synthetic_notch() {
        let mut bg = RgbImage::from_pixel(200, 100, Rgb([40, 80, 120]));
        // Draw a distinct bright pattern around (110, 25) size 40x40
        for y in 25..65 {
            for x in 110..150 {
                let border = x == 110 || x == 149 || y == 25 || y == 64;
                let dx = x as i32 - 130;
                let dy = y as i32 - 45;
                let inner = dx * dx + dy * dy < 100;
                if border || inner {
                    bg.put_pixel(x, y, Rgb([235, 220, 40]));
                }
            }
        }

        // Put the 40x40 piece on a transparent 200x100 canvas at offset (10, 25)
        let mut tpl = RgbaImage::from_pixel(60, 100, Rgba([0, 0, 0, 0]));
        for dy in 0..40 {
            for dx in 0..40 {
                let p = bg.get_pixel(110 + dx, 25 + dy);
                tpl.put_pixel(10 + dx, 25 + dy, Rgba([p[0], p[1], p[2], 255]));
            }
        }

        let res = slide_match(
            &DynamicImage::ImageRgba8(tpl),
            &DynamicImage::ImageRgb8(bg),
            false,
        )
        .unwrap();
        assert_eq!(res.target_x, 10);
        assert_eq!(res.target_y, 25);
        assert!((res.target[0] as i32 - 110).abs() <= 2, "got {:?}", res);
        assert!((res.target[1] as i32 - 25).abs() <= 2, "got {:?}", res);
        // Outer 1px border lies along the cropped template boundary where Canny clamps edges,
        // so edge-map correlation is typically ~0.5+ on exact matches vs ~0.05 elsewhere.
        assert!(res.confidence > 0.4, "low confidence: {}", res.confidence);
    }

    #[test]
    fn slide_comparison_finds_gap() {
        let bg = RgbImage::from_pixel(160, 80, Rgb([100, 100, 100]));
        let mut gap = bg.clone();
        for y in 20..50 {
            for x in 75..105 {
                gap.put_pixel(x, y, Rgb([10, 10, 10]));
            }
        }
        let res = slide_comparison(
            &DynamicImage::ImageRgb8(gap),
            &DynamicImage::ImageRgb8(bg),
            DEFAULT_COMPARISON_THRESHOLD,
        )
        .unwrap();
        assert_eq!(res.target, [77, 19]);
    }
}
