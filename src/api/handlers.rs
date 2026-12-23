use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Form, FromRequest, Multipart, Query, Request, State};
use axum::http::header::CONTENT_TYPE;
use axum::response::Html;
use axum::Json;
use serde_json::{json, Value};

use crate::api::openapi::{INDEX_HTML, OPENAPI_JSON, SWAGGER_HTML};
use crate::api::schemas::{
    parse_bool_field, parse_colors_field, parse_custom_color_ranges_field, parse_f32_field,
    parse_model_field, parse_u8_field, ApiResponse, DetectionJsonRequest, DetectionQuery,
    OcrJsonRequest, OcrQuery, SetCharsetRangeRequest, SlideComparisonJsonRequest,
    SlideMatchJsonRequest,
};
use crate::config::DefaultOcrModel;
use crate::engine::charset::{preset_descriptions, CharsetRangeSpec};
use crate::engine::color_filter::{available_presets, CustomColorRanges};
use crate::engine::detection::{DEFAULT_NMS_THRESHOLD, DEFAULT_SCORE_THRESHOLD};
use crate::engine::image_util::{
    decode_base64_image, decode_form_base64_image, decode_image_bytes, validate_raw_size,
};
use crate::engine::ocr::{OcrOptions, OcrOutput};
use crate::engine::slide::{
    slide_comparison as run_slide_comparison, slide_match as run_slide_match,
    SlideComparisonResult, SlideMatchResult, DEFAULT_COMPARISON_THRESHOLD,
};
use crate::engine::EngineRegistry;
use crate::error::{AppError, AppResult};

pub type AppState = Arc<EngineRegistry>;

fn is_multipart(req: &Request) -> bool {
    req.headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_ascii_lowercase().starts_with("multipart/form-data"))
        .unwrap_or(false)
}

fn is_form_urlencoded(req: &Request) -> bool {
    req.headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| {
            s.to_ascii_lowercase()
                .starts_with("application/x-www-form-urlencoded")
        })
        .unwrap_or(false)
}

pub async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

pub async fn docs() -> Html<&'static str> {
    Html(SWAGGER_HTML)
}

pub async fn openapi_spec() -> ([(axum::http::HeaderName, &'static str); 1], &'static str) {
    ([(CONTENT_TYPE, "application/json; charset=utf-8")], OPENAPI_JSON)
}

pub async fn health(State(state): State<AppState>) -> Json<Value> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "timestamp": (ts * 1000.0).round() / 1000.0,
        "models": state.models_status()
    }))
}

pub async fn config_info(State(state): State<AppState>) -> Json<Value> {
    let presets: Vec<Value> = preset_descriptions()
        .into_iter()
        .map(|(name, code, desc)| json!({ "code": code, "name": name, "description": desc }))
        .collect();
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "default_model": state.default_model,
        "normalization": if state.norm_zero_one { "[0, 1]" } else { "[-1, 1]" },
        "default_charset_range": state.current_default_range(),
        "auth_enabled": state.api_key.is_some(),
        "limits": {
            "max_image_bytes": state.image_limits.max_bytes,
            "max_image_side": state.image_limits.max_side
        },
        "models": state.models_status(),
        "available_colors": available_presets(),
        "charset_range_presets": presets
    }))
}

struct ParsedOcrInput {
    image_bytes: Vec<u8>,
    model: Option<DefaultOcrModel>,
    beta: Option<bool>,
    probability: bool,
    png_fix: bool,
    charset_range: Option<CharsetRangeSpec>,
    colors: Vec<String>,
    custom_color_ranges: Option<CustomColorRanges>,
}

async fn execute_ocr(
    state: AppState,
    query: OcrQuery,
    input: ParsedOcrInput,
) -> AppResult<Json<ApiResponse<OcrOutput>>> {
    let engine = state.select_ocr(input.model.or(query.model), input.beta.or(query.beta))?;
    let limits = state.image_limits;
    let effective_range = input
        .charset_range
        .or_else(|| state.current_default_range());

    let started = Instant::now();
    let model_label = engine.kind_label();

    let output = tokio::task::spawn_blocking(move || -> AppResult<OcrOutput> {
        let img = decode_image_bytes(&input.image_bytes, limits)?;
        let opts = OcrOptions {
            png_fix: input.png_fix,
            probability: input.probability,
            colors: &input.colors,
            custom_color_ranges: input.custom_color_ranges.as_ref(),
            charset_range: effective_range.as_ref(),
        };
        engine.predict(&img, &opts)
    })
    .await
    .map_err(|e| AppError::Internal(format!("inference task failed: {e}")))??;

    Ok(Json(ApiResponse::ok_with_model(
        output,
        model_label,
        started.elapsed().as_secs_f64(),
    )))
}

async fn parse_ocr_multipart(mut mp: Multipart, max_bytes: usize) -> AppResult<ParsedOcrInput> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut image_b64: Option<String> = None;
    let mut model = None;
    let mut beta = None;
    let mut probability = false;
    let mut png_fix = false;
    let mut charset_range = None;
    let mut colors = Vec::new();
    let mut custom_color_ranges = None;

    while let Some(field) = mp
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("invalid multipart payload: {e}")))?
    {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed reading 'file': {e}")))?;
                if !data.is_empty() {
                    validate_raw_size(&data, "file", max_bytes)?;
                    file_bytes = Some(data.to_vec());
                }
            }
            "image" => {
                let text = field
                    .text()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed reading 'image': {e}")))?;
                if !text.trim().is_empty() {
                    image_b64 = Some(text);
                }
            }
            "model" => {
                let text = field
                    .text()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed reading 'model': {e}")))?;
                model = parse_model_field(&text)?;
            }
            "beta" => {
                let text = field
                    .text()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed reading 'beta': {e}")))?;
                if !text.trim().is_empty() {
                    beta = Some(parse_bool_field(&text, "beta")?);
                }
            }
            "probability" => {
                let text = field.text().await.map_err(|e| {
                    AppError::BadRequest(format!("failed reading 'probability': {e}"))
                })?;
                probability = parse_bool_field(&text, "probability")?;
            }
            "png_fix" => {
                let text = field
                    .text()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed reading 'png_fix': {e}")))?;
                png_fix = parse_bool_field(&text, "png_fix")?;
            }
            "charset_range" | "charsets" => {
                let text = field
                    .text()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed reading '{name}': {e}")))?;
                if !text.trim().is_empty() && text.trim() != "null" {
                    charset_range = Some(CharsetRangeSpec::from_form_str(&text)?);
                }
            }
            "colors" => {
                let text = field
                    .text()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed reading 'colors': {e}")))?;
                colors.extend(parse_colors_field(&text)?);
            }
            "custom_color_ranges" => {
                let text = field.text().await.map_err(|e| {
                    AppError::BadRequest(format!("failed reading 'custom_color_ranges': {e}"))
                })?;
                custom_color_ranges = parse_custom_color_ranges_field(&text)?;
            }
            _ => {}
        }
    }

    let image_bytes = if let Some(b) = file_bytes {
        b
    } else if let Some(b64) = image_b64 {
        decode_base64_image(&b64, "image", max_bytes)?
    } else {
        return Err(AppError::BadRequest(
            "either 'file' or 'image' (base64) must be provided".into(),
        ));
    };

    Ok(ParsedOcrInput {
        image_bytes,
        model,
        beta,
        probability,
        png_fix,
        charset_range,
        colors,
        custom_color_ranges,
    })
}

fn parse_ocr_form(pairs: Vec<(String, String)>, max_bytes: usize) -> AppResult<ParsedOcrInput> {
    let mut image_b64: Option<String> = None;
    let mut model = None;
    let mut beta = None;
    let mut probability = false;
    let mut png_fix = false;
    let mut charset_range = None;
    let mut colors = Vec::new();
    let mut custom_color_ranges = None;

    for (name, text) in pairs {
        match name.as_str() {
            "image" => {
                if !text.trim().is_empty() {
                    image_b64 = Some(text);
                }
            }
            "model" => {
                model = parse_model_field(&text)?;
            }
            "beta" => {
                if !text.trim().is_empty() {
                    beta = Some(parse_bool_field(&text, "beta")?);
                }
            }
            "probability" => {
                probability = parse_bool_field(&text, "probability")?;
            }
            "png_fix" => {
                png_fix = parse_bool_field(&text, "png_fix")?;
            }
            "charset_range" | "charsets" => {
                if !text.trim().is_empty() && text.trim() != "null" {
                    charset_range = Some(CharsetRangeSpec::from_form_str(&text)?);
                }
            }
            "colors" => {
                colors.extend(parse_colors_field(&text)?);
            }
            "custom_color_ranges" => {
                custom_color_ranges = parse_custom_color_ranges_field(&text)?;
            }
            _ => {}
        }
    }

    let image_bytes = if let Some(b64) = image_b64 {
        decode_form_base64_image(&b64, "image", max_bytes)?
    } else {
        return Err(AppError::BadRequest(
            "'image' (base64) must be provided".into(),
        ));
    };

    Ok(ParsedOcrInput {
        image_bytes,
        model,
        beta,
        probability,
        png_fix,
        charset_range,
        colors,
        custom_color_ranges,
    })
}

/// `POST /ocr` — accepts `application/json`, `multipart/form-data`, or `application/x-www-form-urlencoded`.
pub async fn ocr(
    State(state): State<AppState>,
    Query(query): Query<OcrQuery>,
    req: Request,
) -> AppResult<Json<ApiResponse<OcrOutput>>> {
    let max_bytes = state.image_limits.max_bytes;
    let parsed = if is_multipart(&req) {
        let mp = Multipart::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid multipart request: {e}")))?;
        parse_ocr_multipart(mp, max_bytes).await?
    } else if is_form_urlencoded(&req) {
        let Form(pairs) = Form::<Vec<(String, String)>>::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid form body: {e}")))?;
        parse_ocr_form(pairs, max_bytes)?
    } else {
        let Json(body) = Json::<OcrJsonRequest>::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid JSON body: {e}")))?;
        let image_bytes = decode_base64_image(&body.image, "image", max_bytes)?;
        ParsedOcrInput {
            image_bytes,
            model: body.model,
            beta: body.beta,
            probability: body.probability,
            png_fix: body.png_fix,
            charset_range: body.charset_range,
            colors: body.colors,
            custom_color_ranges: body.custom_color_ranges,
        }
    };

    execute_ocr(state, query, parsed).await
}

/// `POST /ocr/file` — multipart upload alias matching `ddddocr` built-in API.
pub async fn ocr_file(
    State(state): State<AppState>,
    Query(query): Query<OcrQuery>,
    mp: Multipart,
) -> AppResult<Json<ApiResponse<OcrOutput>>> {
    let parsed = parse_ocr_multipart(mp, state.image_limits.max_bytes).await?;
    execute_ocr(state, query, parsed).await
}

async fn execute_detection(
    state: AppState,
    image_bytes: Vec<u8>,
    score_thr: f32,
    nms_thr: f32,
) -> AppResult<Json<ApiResponse<Vec<[i32; 4]>>>> {
    let engine = state.detection_engine()?;
    let limits = state.image_limits;
    let started = Instant::now();

    let boxes = tokio::task::spawn_blocking(move || -> AppResult<Vec<[i32; 4]>> {
        let img = decode_image_bytes(&image_bytes, limits)?;
        engine.predict(&img, score_thr, nms_thr)
    })
    .await
    .map_err(|e| AppError::Internal(format!("detection task failed: {e}")))??;

    Ok(Json(ApiResponse::ok(boxes, started.elapsed().as_secs_f64())))
}

async fn parse_detection_multipart(
    mut mp: Multipart,
    query: &DetectionQuery,
    max_bytes: usize,
) -> AppResult<(Vec<u8>, f32, f32)> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut image_b64: Option<String> = None;
    let mut score_thr = None;
    let mut nms_thr = None;

    while let Some(field) = mp
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("invalid multipart payload: {e}")))?
    {
        match field.name().unwrap_or_default() {
            "file" => {
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed reading 'file': {e}")))?;
                if !data.is_empty() {
                    validate_raw_size(&data, "file", max_bytes)?;
                    file_bytes = Some(data.to_vec());
                }
            }
            "image" => {
                let text = field
                    .text()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed reading 'image': {e}")))?;
                if !text.trim().is_empty() {
                    image_b64 = Some(text);
                }
            }
            "score_threshold" => {
                let text = field.text().await.map_err(|e| {
                    AppError::BadRequest(format!("failed reading 'score_threshold': {e}"))
                })?;
                score_thr = parse_f32_field(&text, "score_threshold")?;
            }
            "nms_threshold" => {
                let text = field.text().await.map_err(|e| {
                    AppError::BadRequest(format!("failed reading 'nms_threshold': {e}"))
                })?;
                nms_thr = parse_f32_field(&text, "nms_threshold")?;
            }
            _ => {}
        }
    }

    let image_bytes = if let Some(b) = file_bytes {
        b
    } else if let Some(b64) = image_b64 {
        decode_base64_image(&b64, "image", max_bytes)?
    } else {
        return Err(AppError::BadRequest(
            "either 'file' or 'image' (base64) must be provided".into(),
        ));
    };

    Ok((
        image_bytes,
        score_thr
            .or(query.score_threshold)
            .unwrap_or(DEFAULT_SCORE_THRESHOLD),
        nms_thr
            .or(query.nms_threshold)
            .unwrap_or(DEFAULT_NMS_THRESHOLD),
    ))
}

fn parse_detection_form(
    pairs: Vec<(String, String)>,
    query: &DetectionQuery,
    max_bytes: usize,
) -> AppResult<(Vec<u8>, f32, f32)> {
    let mut image_b64: Option<String> = None;
    let mut score_thr = None;
    let mut nms_thr = None;

    for (name, text) in pairs {
        match name.as_str() {
            "image" => {
                if !text.trim().is_empty() {
                    image_b64 = Some(text);
                }
            }
            "score_threshold" => {
                score_thr = parse_f32_field(&text, "score_threshold")?;
            }
            "nms_threshold" => {
                nms_thr = parse_f32_field(&text, "nms_threshold")?;
            }
            _ => {}
        }
    }

    let image_bytes = if let Some(b64) = image_b64 {
        decode_form_base64_image(&b64, "image", max_bytes)?
    } else {
        return Err(AppError::BadRequest(
            "'image' (base64) must be provided".into(),
        ));
    };

    Ok((
        image_bytes,
        score_thr
            .or(query.score_threshold)
            .unwrap_or(DEFAULT_SCORE_THRESHOLD),
        nms_thr
            .or(query.nms_threshold)
            .unwrap_or(DEFAULT_NMS_THRESHOLD),
    ))
}

/// `POST /det` and `POST /detection` — accepts JSON, `multipart/form-data`, or `application/x-www-form-urlencoded`.
pub async fn detection(
    State(state): State<AppState>,
    Query(query): Query<DetectionQuery>,
    req: Request,
) -> AppResult<Json<ApiResponse<Vec<[i32; 4]>>>> {
    let max_bytes = state.image_limits.max_bytes;
    let (image_bytes, score_thr, nms_thr) = if is_multipart(&req) {
        let mp = Multipart::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid multipart request: {e}")))?;
        parse_detection_multipart(mp, &query, max_bytes).await?
    } else if is_form_urlencoded(&req) {
        let Form(pairs) = Form::<Vec<(String, String)>>::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid form body: {e}")))?;
        parse_detection_form(pairs, &query, max_bytes)?
    } else {
        let Json(body) = Json::<DetectionJsonRequest>::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid JSON body: {e}")))?;
        let image_bytes = decode_base64_image(&body.image, "image", max_bytes)?;
        let (s, n) = body.thresholds(&query);
        (image_bytes, s, n)
    };

    execute_detection(state, image_bytes, score_thr, nms_thr).await
}

/// `POST /det/file` — multipart upload alias matching `ddddocr` built-in API.
pub async fn detection_file(
    State(state): State<AppState>,
    Query(query): Query<DetectionQuery>,
    mp: Multipart,
) -> AppResult<Json<ApiResponse<Vec<[i32; 4]>>>> {
    let (image_bytes, score_thr, nms_thr) =
        parse_detection_multipart(mp, &query, state.image_limits.max_bytes).await?;
    execute_detection(state, image_bytes, score_thr, nms_thr).await
}

fn parse_slide_match_form(
    pairs: Vec<(String, String)>,
    max_bytes: usize,
) -> AppResult<(Vec<u8>, Vec<u8>, bool)> {
    let mut target_b64: Option<String> = None;
    let mut bg_b64: Option<String> = None;
    let mut simple_target = false;

    for (name, text) in pairs {
        match name.as_str() {
            "target" | "target_image" => {
                if !text.trim().is_empty() {
                    target_b64 = Some(text);
                }
            }
            "background" | "background_image" => {
                if !text.trim().is_empty() {
                    bg_b64 = Some(text);
                }
            }
            "simple_target" => {
                simple_target = parse_bool_field(&text, "simple_target")?;
            }
            _ => {}
        }
    }

    let tb = if let Some(s) = target_b64 {
        decode_form_base64_image(&s, "target", max_bytes)?
    } else {
        return Err(AppError::BadRequest(
            "'target' or 'target_image' must be provided".into(),
        ));
    };

    let bb = if let Some(s) = bg_b64 {
        decode_form_base64_image(&s, "background", max_bytes)?
    } else {
        return Err(AppError::BadRequest(
            "'background' or 'background_image' must be provided".into(),
        ));
    };

    Ok((tb, bb, simple_target))
}

/// `POST /slide_match` — accepts JSON, `multipart/form-data`, or `application/x-www-form-urlencoded`.
pub async fn slide_match(
    State(state): State<AppState>,
    req: Request,
) -> AppResult<Json<ApiResponse<SlideMatchResult>>> {
    let max_bytes = state.image_limits.max_bytes;
    let (target_bytes, bg_bytes, simple_target) = if is_multipart(&req) {
        let mut mp = Multipart::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid multipart request: {e}")))?;

        let mut target_file: Option<Vec<u8>> = None;
        let mut bg_file: Option<Vec<u8>> = None;
        let mut target_b64: Option<String> = None;
        let mut bg_b64: Option<String> = None;
        let mut simple_target = false;

        while let Some(field) = mp
            .next_field()
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid multipart payload: {e}")))?
        {
            match field.name().unwrap_or_default() {
                "target_file" => {
                    let data = field.bytes().await.map_err(|e| {
                        AppError::BadRequest(format!("failed reading 'target_file': {e}"))
                    })?;
                    if !data.is_empty() {
                        validate_raw_size(&data, "target_file", max_bytes)?;
                        target_file = Some(data.to_vec());
                    }
                }
                "background_file" => {
                    let data = field.bytes().await.map_err(|e| {
                        AppError::BadRequest(format!("failed reading 'background_file': {e}"))
                    })?;
                    if !data.is_empty() {
                        validate_raw_size(&data, "background_file", max_bytes)?;
                        bg_file = Some(data.to_vec());
                    }
                }
                "target" | "target_image" => {
                    let text = field.text().await.map_err(|e| {
                        AppError::BadRequest(format!("failed reading 'target': {e}"))
                    })?;
                    if !text.trim().is_empty() {
                        target_b64 = Some(text);
                    }
                }
                "background" | "background_image" => {
                    let text = field.text().await.map_err(|e| {
                        AppError::BadRequest(format!("failed reading 'background': {e}"))
                    })?;
                    if !text.trim().is_empty() {
                        bg_b64 = Some(text);
                    }
                }
                "simple_target" => {
                    let text = field.text().await.map_err(|e| {
                        AppError::BadRequest(format!("failed reading 'simple_target': {e}"))
                    })?;
                    simple_target = parse_bool_field(&text, "simple_target")?;
                }
                _ => {}
            }
        }

        let tb = if let Some(b) = target_file {
            b
        } else if let Some(s) = target_b64 {
            decode_base64_image(&s, "target", max_bytes)?
        } else {
            return Err(AppError::BadRequest(
                "either 'target_file' or 'target' must be provided".into(),
            ));
        };

        let bb = if let Some(b) = bg_file {
            b
        } else if let Some(s) = bg_b64 {
            decode_base64_image(&s, "background", max_bytes)?
        } else {
            return Err(AppError::BadRequest(
                "either 'background_file' or 'background' must be provided".into(),
            ));
        };

        (tb, bb, simple_target)
    } else if is_form_urlencoded(&req) {
        let Form(pairs) = Form::<Vec<(String, String)>>::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid form body: {e}")))?;
        parse_slide_match_form(pairs, max_bytes)?
    } else {
        let Json(body) = Json::<SlideMatchJsonRequest>::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid JSON body: {e}")))?;
        let tb = decode_base64_image(&body.target_image, "target_image", max_bytes)?;
        let bb = decode_base64_image(&body.background_image, "background_image", max_bytes)?;
        (tb, bb, body.simple_target)
    };

    let limits = state.image_limits;
    let started = Instant::now();
    let result = tokio::task::spawn_blocking(move || -> AppResult<SlideMatchResult> {
        let target = decode_image_bytes(&target_bytes, limits)?;
        let background = decode_image_bytes(&bg_bytes, limits)?;
        run_slide_match(&target, &background, simple_target)
    })
    .await
    .map_err(|e| AppError::Internal(format!("slide_match task failed: {e}")))??;

    Ok(Json(ApiResponse::ok(result, started.elapsed().as_secs_f64())))
}

fn parse_slide_comparison_form(
    pairs: Vec<(String, String)>,
    max_bytes: usize,
) -> AppResult<(Vec<u8>, Vec<u8>, u8)> {
    let mut target_b64: Option<String> = None;
    let mut bg_b64: Option<String> = None;
    let mut threshold = None;

    for (name, text) in pairs {
        match name.as_str() {
            "target" | "target_image" => {
                if !text.trim().is_empty() {
                    target_b64 = Some(text);
                }
            }
            "background" | "background_image" => {
                if !text.trim().is_empty() {
                    bg_b64 = Some(text);
                }
            }
            "threshold" => {
                threshold = parse_u8_field(&text, "threshold")?;
            }
            _ => {}
        }
    }

    let tb = if let Some(s) = target_b64 {
        decode_form_base64_image(&s, "target", max_bytes)?
    } else {
        return Err(AppError::BadRequest(
            "'target' or 'target_image' must be provided".into(),
        ));
    };

    let bb = if let Some(s) = bg_b64 {
        decode_form_base64_image(&s, "background", max_bytes)?
    } else {
        return Err(AppError::BadRequest(
            "'background' or 'background_image' must be provided".into(),
        ));
    };

    Ok((tb, bb, threshold.unwrap_or(DEFAULT_COMPARISON_THRESHOLD)))
}

/// `POST /slide_comparison` — accepts JSON, `multipart/form-data`, or `application/x-www-form-urlencoded`.
pub async fn slide_comparison(
    State(state): State<AppState>,
    req: Request,
) -> AppResult<Json<ApiResponse<SlideComparisonResult>>> {
    let max_bytes = state.image_limits.max_bytes;
    let (target_bytes, bg_bytes, threshold) = if is_multipart(&req) {
        let mut mp = Multipart::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid multipart request: {e}")))?;

        let mut target_file: Option<Vec<u8>> = None;
        let mut bg_file: Option<Vec<u8>> = None;
        let mut target_b64: Option<String> = None;
        let mut bg_b64: Option<String> = None;
        let mut threshold = None;

        while let Some(field) = mp
            .next_field()
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid multipart payload: {e}")))?
        {
            match field.name().unwrap_or_default() {
                "target_file" => {
                    let data = field.bytes().await.map_err(|e| {
                        AppError::BadRequest(format!("failed reading 'target_file': {e}"))
                    })?;
                    if !data.is_empty() {
                        validate_raw_size(&data, "target_file", max_bytes)?;
                        target_file = Some(data.to_vec());
                    }
                }
                "background_file" => {
                    let data = field.bytes().await.map_err(|e| {
                        AppError::BadRequest(format!("failed reading 'background_file': {e}"))
                    })?;
                    if !data.is_empty() {
                        validate_raw_size(&data, "background_file", max_bytes)?;
                        bg_file = Some(data.to_vec());
                    }
                }
                "target" | "target_image" => {
                    let text = field.text().await.map_err(|e| {
                        AppError::BadRequest(format!("failed reading 'target': {e}"))
                    })?;
                    if !text.trim().is_empty() {
                        target_b64 = Some(text);
                    }
                }
                "background" | "background_image" => {
                    let text = field.text().await.map_err(|e| {
                        AppError::BadRequest(format!("failed reading 'background': {e}"))
                    })?;
                    if !text.trim().is_empty() {
                        bg_b64 = Some(text);
                    }
                }
                "threshold" => {
                    let text = field.text().await.map_err(|e| {
                        AppError::BadRequest(format!("failed reading 'threshold': {e}"))
                    })?;
                    threshold = parse_u8_field(&text, "threshold")?;
                }
                _ => {}
            }
        }

        let tb = if let Some(b) = target_file {
            b
        } else if let Some(s) = target_b64 {
            decode_base64_image(&s, "target", max_bytes)?
        } else {
            return Err(AppError::BadRequest(
                "either 'target_file' or 'target' must be provided".into(),
            ));
        };

        let bb = if let Some(b) = bg_file {
            b
        } else if let Some(s) = bg_b64 {
            decode_base64_image(&s, "background", max_bytes)?
        } else {
            return Err(AppError::BadRequest(
                "either 'background_file' or 'background' must be provided".into(),
            ));
        };

        (tb, bb, threshold.unwrap_or(DEFAULT_COMPARISON_THRESHOLD))
    } else if is_form_urlencoded(&req) {
        let Form(pairs) = Form::<Vec<(String, String)>>::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid form body: {e}")))?;
        parse_slide_comparison_form(pairs, max_bytes)?
    } else {
        let Json(body) = Json::<SlideComparisonJsonRequest>::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid JSON body: {e}")))?;
        let tb = decode_base64_image(&body.target_image, "target_image", max_bytes)?;
        let bb = decode_base64_image(&body.background_image, "background_image", max_bytes)?;
        (tb, bb, body.threshold())
    };

    let limits = state.image_limits;
    let started = Instant::now();
    let result = tokio::task::spawn_blocking(move || -> AppResult<SlideComparisonResult> {
        let target = decode_image_bytes(&target_bytes, limits)?;
        let background = decode_image_bytes(&bg_bytes, limits)?;
        run_slide_comparison(&target, &background, threshold)
    })
    .await
    .map_err(|e| AppError::Internal(format!("slide_comparison task failed: {e}")))??;

    Ok(Json(ApiResponse::ok(result, started.elapsed().as_secs_f64())))
}

fn parse_set_charset_range_form(
    pairs: Vec<(String, String)>,
) -> AppResult<Option<CharsetRangeSpec>> {
    let mut charset_range = None;
    for (name, text) in pairs {
        if matches!(name.as_str(), "charset_range" | "charsets") {
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed == "null" {
                charset_range = None;
            } else {
                charset_range = Some(CharsetRangeSpec::from_form_str(trimmed)?);
            }
        }
    }
    Ok(charset_range)
}

/// `POST /set_charset_range` — sets or clears (`null`) the default fallback charset range.
/// Accepts `application/json` or `application/x-www-form-urlencoded`.
/// Note: per-request `charset_range` on `/ocr` is preferred and completely lock-free/stateless.
pub async fn set_charset_range(
    State(state): State<AppState>,
    req: Request,
) -> AppResult<Json<Value>> {
    let charset_range = if is_form_urlencoded(&req) {
        let Form(pairs) = Form::<Vec<(String, String)>>::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid form body: {e}")))?;
        parse_set_charset_range_form(pairs)?
    } else {
        let Json(body) = Json::<SetCharsetRangeRequest>::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("invalid JSON body: {e}")))?;
        body.charset_range
    };

    let started = Instant::now();
    state.set_default_range(charset_range.clone())?;
    Ok(Json(json!({
        "code": 200,
        "message": "success",
        "result": if charset_range.is_some() { "charset range updated" } else { "charset range cleared" },
        "charset_range": charset_range,
        "processing_time": (started.elapsed().as_secs_f64() * 1_000_000.0).round() / 1_000_000.0
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use base64::Engine as _;

    #[tokio::test]
    async fn form_urlencoded_ocr_with_unescaped_plus_and_repeated_colors() {
        let raw = vec![0xfb, 0xef, 0xbe, 0xfb, 0xef, 0x89, 0x50, 0x4e, 0x47];
        let b64 = base64::engine::general_purpose::STANDARD.encode(&raw);
        assert!(b64.contains('+'));

        // Simulate raw `curl -d "image=<base64>&model=beta&..."` without percent-encoding '+' or '='
        let body = format!(
            "image={b64}&model=beta&probability=1&png_fix=true&charset_range=6&colors=red&colors=green,blue"
        );
        let req = Request::builder()
            .method("POST")
            .uri("/ocr")
            .header(CONTENT_TYPE, "application/x-www-form-urlencoded; charset=utf-8")
            .body(Body::from(body))
            .unwrap();

        assert!(is_form_urlencoded(&req));
        let Form(pairs) = Form::<Vec<(String, String)>>::from_request(req, &())
            .await
            .unwrap();
        let parsed = parse_ocr_form(pairs, 1024 * 1024).unwrap();

        assert_eq!(parsed.image_bytes, raw);
        assert_eq!(parsed.model, Some(DefaultOcrModel::Beta));
        assert!(parsed.probability);
        assert!(parsed.png_fix);
        assert!(matches!(parsed.charset_range, Some(CharsetRangeSpec::Preset(6))));
        assert_eq!(parsed.colors, vec!["red", "green", "blue"]);
    }

    #[tokio::test]
    async fn form_urlencoded_detection_slide_and_charset_range() {
        let raw_a = vec![0xfb, 0xef, 0x11, 0x22];
        let raw_b = vec![0xfb, 0xef, 0x33, 0x44];
        let b64_a = base64::engine::general_purpose::STANDARD.encode(&raw_a);
        let b64_b = base64::engine::general_purpose::STANDARD.encode(&raw_b);

        // Detection
        let req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/x-www-form-urlencoded")
            .body(Body::from(format!(
                "image={b64_a}&score_threshold=0.25&nms_threshold=0.5"
            )))
            .unwrap();
        let Form(pairs) = Form::<Vec<(String, String)>>::from_request(req, &())
            .await
            .unwrap();
        let (bytes, s, n) =
            parse_detection_form(pairs, &DetectionQuery::default(), 1024 * 1024).unwrap();
        assert_eq!(bytes, raw_a);
        assert!((s - 0.25).abs() < 1e-6);
        assert!((n - 0.5).abs() < 1e-6);

        // Slide match
        let req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/x-www-form-urlencoded")
            .body(Body::from(format!(
                "target={b64_a}&background={b64_b}&simple_target=true"
            )))
            .unwrap();
        let Form(pairs) = Form::<Vec<(String, String)>>::from_request(req, &())
            .await
            .unwrap();
        let (tb, bb, simple) = parse_slide_match_form(pairs, 1024 * 1024).unwrap();
        assert_eq!(tb, raw_a);
        assert_eq!(bb, raw_b);
        assert!(simple);

        // Slide comparison
        let req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/x-www-form-urlencoded")
            .body(Body::from(format!(
                "target_image={b64_a}&background_image={b64_b}&threshold=64"
            )))
            .unwrap();
        let Form(pairs) = Form::<Vec<(String, String)>>::from_request(req, &())
            .await
            .unwrap();
        let (tb, bb, thr) = parse_slide_comparison_form(pairs, 1024 * 1024).unwrap();
        assert_eq!(tb, raw_a);
        assert_eq!(bb, raw_b);
        assert_eq!(thr, 64);

        // Set & clear charset_range
        let parsed = parse_set_charset_range_form(vec![("charset_range".into(), "0".into())]).unwrap();
        assert!(matches!(parsed, Some(CharsetRangeSpec::Preset(0))));
        let cleared = parse_set_charset_range_form(vec![("charset_range".into(), "null".into())]).unwrap();
        assert!(cleared.is_none());
    }
}
