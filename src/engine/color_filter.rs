use std::collections::HashMap;

use image::{DynamicImage, Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use crate::error::{AppError, AppResult};

pub type HsvRange = ([u8; 3], [u8; 3]);

/// Supports both ddddocr API formats for `custom_color_ranges`:
/// 1. Named flat triples (README / built-in API): `{"light_blue": [[90, 30, 30], [110, 255, 255]]}`
/// 2. Named range pairs: `{"my_red": [[[0, 50, 50], [10, 255, 255]], [[170, 50, 50], [180, 255, 255]]]}`
/// 3. Direct list of range pairs (v1.6 core): `[[[0, 50, 50], [10, 255, 255]]]`
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CustomColorRanges {
    Pairs(Vec<[[u8; 3]; 2]>),
    NamedFlat(HashMap<String, Vec<[u8; 3]>>),
    NamedPairs(HashMap<String, Vec<[[u8; 3]; 2]>>),
}

pub fn available_presets() -> &'static [&'static str] {
    &[
        "red", "green", "blue", "yellow", "orange", "purple", "pink", "brown", "cyan", "black",
        "white", "gray",
    ]
}

fn preset_ranges(name: &str) -> Option<&'static [HsvRange]> {
    match name {
        "red" => Some(&[([0, 50, 50], [10, 255, 255]), ([170, 50, 50], [180, 255, 255])]),
        "green" => Some(&[([35, 50, 50], [85, 255, 255])]),
        "blue" => Some(&[([90, 50, 50], [130, 255, 255])]),
        "yellow" => Some(&[([20, 50, 50], [40, 255, 255])]),
        "orange" => Some(&[([10, 50, 50], [20, 255, 255])]),
        "purple" => Some(&[([130, 50, 50], [170, 255, 255])]),
        "pink" => Some(&[([140, 50, 50], [170, 255, 255])]),
        "brown" => Some(&[([0, 50, 50], [20, 255, 150])]),
        "cyan" => Some(&[([80, 50, 50], [100, 255, 255])]),
        "black" => Some(&[([0, 0, 0], [180, 255, 50])]),
        "white" => Some(&[([0, 0, 200], [180, 30, 255])]),
        "gray" | "grey" => Some(&[([0, 0, 50], [180, 30, 200])]),
        _ => None,
    }
}

fn parse_flat_triples(key: &str, triples: &[[u8; 3]]) -> AppResult<Vec<HsvRange>> {
    if triples.is_empty() || triples.len() % 2 != 0 {
        return Err(AppError::BadRequest(format!(
            "custom_color_ranges['{key}'] must contain an even, non-empty list of [H, S, V] triples"
        )));
    }
    let mut out = Vec::with_capacity(triples.len() / 2);
    for pair in triples.chunks_exact(2) {
        validate_hsv_pair(pair[0], pair[1])?;
        out.push((pair[0], pair[1]));
    }
    Ok(out)
}

fn validate_hsv_pair(lower: [u8; 3], upper: [u8; 3]) -> AppResult<()> {
    if lower[0] > 180 || upper[0] > 180 {
        return Err(AppError::BadRequest(format!(
            "OpenCV HSV hue value must be in 0..=180, got lower={} upper={}",
            lower[0], upper[0]
        )));
    }
    if lower[0] > upper[0] || lower[1] > upper[1] || lower[2] > upper[2] {
        return Err(AppError::BadRequest(format!(
            "HSV lower bound {lower:?} must be <= upper bound {upper:?}"
        )));
    }
    Ok(())
}

/// Resolve preset names and optional custom ranges into concrete OpenCV HSV ranges.
pub fn resolve_hsv_ranges(
    colors: &[String],
    custom: Option<&CustomColorRanges>,
) -> AppResult<Vec<HsvRange>> {
    let mut named_custom: HashMap<String, Vec<HsvRange>> = HashMap::new();
    let mut direct_ranges: Vec<HsvRange> = Vec::new();

    if let Some(c) = custom {
        match c {
            CustomColorRanges::Pairs(pairs) => {
                for pair in pairs {
                    validate_hsv_pair(pair[0], pair[1])?;
                    direct_ranges.push((pair[0], pair[1]));
                }
            }
            CustomColorRanges::NamedFlat(map) => {
                for (k, v) in map {
                    let parsed = parse_flat_triples(k, v)?;
                    named_custom.insert(k.trim().to_lowercase(), parsed);
                }
            }
            CustomColorRanges::NamedPairs(map) => {
                for (k, pairs) in map {
                    if pairs.is_empty() {
                        return Err(AppError::BadRequest(format!(
                            "custom_color_ranges['{k}'] cannot be empty"
                        )));
                    }
                    let mut out = Vec::with_capacity(pairs.len());
                    for pair in pairs {
                        validate_hsv_pair(pair[0], pair[1])?;
                        out.push((pair[0], pair[1]));
                    }
                    named_custom.insert(k.trim().to_lowercase(), out);
                }
            }
        }
    }

    let mut ranges = direct_ranges;

    if colors.is_empty() {
        // When `colors` is omitted but named custom ranges are provided, apply all of them.
        for vals in named_custom.into_values() {
            ranges.extend(vals);
        }
    } else {
        for color in colors {
            let key = color.trim().to_lowercase();
            if key.is_empty() {
                continue;
            }
            if let Some(custom_vals) = named_custom.get(&key) {
                ranges.extend_from_slice(custom_vals);
            } else if let Some(preset_vals) = preset_ranges(&key) {
                ranges.extend_from_slice(preset_vals);
            } else {
                return Err(AppError::BadRequest(format!(
                    "unsupported color preset '{color}'; available: {}",
                    available_presets().join(", ")
                )));
            }
        }
    }

    Ok(ranges)
}

/// Convert RGB (0..=255) to OpenCV 8-bit HSV:
/// H in 0..=180 (half-degrees), S in 0..=255, V in 0..=255.
#[inline]
pub fn rgb_to_opencv_hsv(r: u8, g: u8, b: u8) -> [u8; 3] {
    let vmax = r.max(g).max(b);
    let vmin = r.min(g).min(b);
    let diff = vmax - vmin;

    let v = vmax;
    if diff == 0 {
        return [0, 0, v];
    }

    let s = ((255.0 * diff as f32) / vmax as f32).round() as u8;
    let rf = r as f32;
    let gf = g as f32;
    let bf = b as f32;
    let df = diff as f32;

    let mut h_deg = if vmax == r {
        60.0 * (gf - bf) / df
    } else if vmax == g {
        120.0 + 60.0 * (bf - rf) / df
    } else {
        240.0 + 60.0 * (rf - gf) / df
    };
    if h_deg < 0.0 {
        h_deg += 360.0;
    }
    let h = (h_deg * 0.5).round().clamp(0.0, 180.0) as u8;
    [h, s, v]
}

/// Keep pixels whose OpenCV HSV value falls in any range; replace all other pixels with white.
pub fn apply_color_filter(img: &DynamicImage, ranges: &[HsvRange]) -> DynamicImage {
    if ranges.is_empty() {
        return img.clone();
    }
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let mut out = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));

    for (src, dst) in rgb.pixels().zip(out.pixels_mut()) {
        let hsv = rgb_to_opencv_hsv(src[0], src[1], src[2]);
        let matched = ranges.iter().any(|(lo, hi)| {
            hsv[0] >= lo[0]
                && hsv[0] <= hi[0]
                && hsv[1] >= lo[1]
                && hsv[1] <= hi[1]
                && hsv[2] >= lo[2]
                && hsv[2] <= hi[2]
        });
        if matched {
            *dst = *src;
        }
    }

    DynamicImage::ImageRgb8(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_colors_hsv() {
        assert_eq!(rgb_to_opencv_hsv(255, 0, 0), [0, 255, 255]);
        assert_eq!(rgb_to_opencv_hsv(0, 255, 0), [60, 255, 255]);
        assert_eq!(rgb_to_opencv_hsv(0, 0, 255), [120, 255, 255]);
        assert_eq!(rgb_to_opencv_hsv(255, 255, 255), [0, 0, 255]);
        assert_eq!(rgb_to_opencv_hsv(0, 0, 0), [0, 0, 0]);
    }

    #[test]
    fn filters_green_and_whitens_red() {
        let mut img = RgbImage::new(2, 1);
        img.put_pixel(0, 0, Rgb([0, 200, 0]));
        img.put_pixel(1, 0, Rgb([220, 20, 20]));
        let ranges = resolve_hsv_ranges(&["green".into()], None).unwrap();
        let filtered = apply_color_filter(&DynamicImage::ImageRgb8(img), &ranges).to_rgb8();
        assert_eq!(*filtered.get_pixel(0, 0), Rgb([0, 200, 0]));
        assert_eq!(*filtered.get_pixel(1, 0), Rgb([255, 255, 255]));
    }
}
