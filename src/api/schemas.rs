use serde::{Deserialize, Serialize};

use crate::config::DefaultOcrModel;
use crate::engine::charset::CharsetRangeSpec;
use crate::engine::color_filter::CustomColorRanges;
use crate::engine::detection::{DEFAULT_NMS_THRESHOLD, DEFAULT_SCORE_THRESHOLD};
use crate::engine::slide::DEFAULT_COMPARISON_THRESHOLD;
use crate::error::{AppError, AppResult};

#[derive(Debug, Serialize)]
pub struct ApiResponse<T: Serialize> {
    pub code: u16,
    pub message: &'static str,
    pub result: T,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<&'static str>,
    /// Processing duration in seconds (compatible with `ddddocr` built-in API).
    pub processing_time: f64,
}

impl<T: Serialize> ApiResponse<T> {
    pub fn ok(result: T, elapsed_secs: f64) -> Self {
        Self {
            code: 200,
            message: "success",
            result,
            model: None,
            processing_time: round_secs(elapsed_secs),
        }
    }

    pub fn ok_with_model(result: T, model: &'static str, elapsed_secs: f64) -> Self {
        Self {
            code: 200,
            message: "success",
            result,
            model: Some(model),
            processing_time: round_secs(elapsed_secs),
        }
    }
}

#[inline]
fn round_secs(secs: f64) -> f64 {
    (secs * 1_000_000.0).round() / 1_000_000.0
}

#[derive(Debug, Default, Deserialize)]
pub struct OcrQuery {
    pub model: Option<DefaultOcrModel>,
    pub beta: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct OcrJsonRequest {
    pub image: String,
    #[serde(default)]
    pub model: Option<DefaultOcrModel>,
    #[serde(default)]
    pub beta: Option<bool>,
    #[serde(default)]
    pub probability: bool,
    #[serde(default)]
    pub png_fix: bool,
    #[serde(default, alias = "charsets")]
    pub charset_range: Option<CharsetRangeSpec>,
    #[serde(default)]
    pub colors: Vec<String>,
    #[serde(default)]
    pub custom_color_ranges: Option<CustomColorRanges>,
}

#[derive(Debug, Default, Deserialize)]
pub struct DetectionQuery {
    pub score_threshold: Option<f32>,
    pub nms_threshold: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub struct DetectionJsonRequest {
    pub image: String,
    #[serde(default)]
    pub score_threshold: Option<f32>,
    #[serde(default)]
    pub nms_threshold: Option<f32>,
}

impl DetectionJsonRequest {
    pub fn thresholds(&self, query: &DetectionQuery) -> (f32, f32) {
        let score = self
            .score_threshold
            .or(query.score_threshold)
            .unwrap_or(DEFAULT_SCORE_THRESHOLD);
        let nms = self
            .nms_threshold
            .or(query.nms_threshold)
            .unwrap_or(DEFAULT_NMS_THRESHOLD);
        (score, nms)
    }
}

#[derive(Debug, Deserialize)]
pub struct SlideMatchJsonRequest {
    #[serde(alias = "target")]
    pub target_image: String,
    #[serde(alias = "background")]
    pub background_image: String,
    #[serde(default)]
    pub simple_target: bool,
}

#[derive(Debug, Deserialize)]
pub struct SlideComparisonJsonRequest {
    #[serde(alias = "target")]
    pub target_image: String,
    #[serde(alias = "background")]
    pub background_image: String,
    #[serde(default)]
    pub threshold: Option<u8>,
}

impl SlideComparisonJsonRequest {
    pub fn threshold(&self) -> u8 {
        self.threshold.unwrap_or(DEFAULT_COMPARISON_THRESHOLD)
    }
}

#[derive(Debug, Deserialize)]
pub struct SetCharsetRangeRequest {
    #[serde(default, alias = "charsets")]
    pub charset_range: Option<CharsetRangeSpec>,
}

pub fn parse_bool_field(raw: &str, field: &str) -> AppResult<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "y" | "on" => Ok(true),
        "false" | "0" | "no" | "n" | "off" | "" => Ok(false),
        other => Err(AppError::BadRequest(format!(
            "invalid boolean value '{other}' for field '{field}'"
        ))),
    }
}

pub fn parse_model_field(raw: &str) -> AppResult<Option<DefaultOcrModel>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => Ok(None),
        "default" | "old" => Ok(Some(DefaultOcrModel::Default)),
        "beta" => Ok(Some(DefaultOcrModel::Beta)),
        "custom" => Ok(Some(DefaultOcrModel::Custom)),
        other => Err(AppError::BadRequest(format!(
            "invalid model '{other}'; expected default, beta, or custom"
        ))),
    }
}

pub fn parse_colors_field(raw: &str) -> AppResult<Vec<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        let list: Vec<String> = serde_json::from_str(trimmed)
            .map_err(|e| AppError::BadRequest(format!("invalid colors JSON array: {e}")))?;
        return Ok(list
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect());
    }
    Ok(trimmed
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect())
}

pub fn parse_custom_color_ranges_field(raw: &str) -> AppResult<Option<CustomColorRanges>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(None);
    }
    let parsed: CustomColorRanges = serde_json::from_str(trimmed)
        .map_err(|e| AppError::BadRequest(format!("invalid custom_color_ranges JSON: {e}")))?;
    Ok(Some(parsed))
}

pub fn parse_f32_field(raw: &str, field: &str) -> AppResult<Option<f32>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let val: f32 = trimmed
        .parse()
        .map_err(|_| AppError::BadRequest(format!("invalid float for field '{field}'")))?;
    if !val.is_finite() {
        return Err(AppError::BadRequest(format!(
            "field '{field}' must be finite"
        )));
    }
    Ok(Some(val))
}

pub fn parse_u8_field(raw: &str, field: &str) -> AppResult<Option<u8>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let val: u8 = trimmed
        .parse()
        .map_err(|_| AppError::BadRequest(format!("invalid integer (0..=255) for '{field}'")))?;
    Ok(Some(val))
}
