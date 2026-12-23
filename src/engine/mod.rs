pub mod charset;
pub mod color_filter;
pub mod detection;
pub mod image_util;
pub mod ocr;
pub mod slide;

use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use serde::Serialize;
use tracing::{info, warn};

use crate::config::{Config, DefaultOcrModel};
use crate::engine::charset::CharsetRangeSpec;
use crate::engine::detection::DetectionEngine;
use crate::engine::image_util::ImageLimits;
use crate::engine::ocr::{OcrEngine, SessionOptions};
use crate::error::{AppError, AppResult};

#[derive(Debug, Clone, Serialize)]
pub struct LoadedModelSummary {
    pub loaded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub charset_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_size: Option<usize>,
}

impl LoadedModelSummary {
    fn absent() -> Self {
        Self {
            loaded: false,
            path: None,
            charset_size: None,
            pool_size: None,
        }
    }

    fn from_ocr(engine: &OcrEngine) -> Self {
        Self {
            loaded: true,
            path: Some(engine.model_path().display().to_string()),
            charset_size: Some(engine.charset_len()),
            pool_size: Some(engine.pool_size()),
        }
    }

    fn from_det(engine: &DetectionEngine) -> Self {
        Self {
            loaded: true,
            path: Some(engine.model_path().display().to_string()),
            charset_size: None,
            pool_size: Some(engine.pool_size()),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelsStatus {
    pub ocr_default: LoadedModelSummary,
    pub ocr_beta: LoadedModelSummary,
    pub ocr_custom: LoadedModelSummary,
    pub detection: LoadedModelSummary,
    pub slide: bool,
}

pub struct EngineRegistry {
    pub ocr_default: Option<Arc<OcrEngine>>,
    pub ocr_beta: Option<Arc<OcrEngine>>,
    pub ocr_custom: Option<Arc<OcrEngine>>,
    pub detection: Option<Arc<DetectionEngine>>,
    pub default_model: DefaultOcrModel,
    pub norm_zero_one: bool,
    pub image_limits: ImageLimits,
    pub api_key: Option<String>,
    pub default_charset_range: RwLock<Option<CharsetRangeSpec>>,
}

impl EngineRegistry {
    pub fn load_from_config(cfg: &Config) -> AppResult<Self> {
        let session_opts = SessionOptions {
            intra_threads: cfg.intra_threads,
            inter_threads: cfg.inter_threads,
            pool_size: cfg.pool_size.max(1),
        };

        let ocr_default = load_optional_model(
            cfg.ocr,
            cfg.ocr_model.as_deref(),
            &cfg.models_dir.join("common_old.onnx"),
            "default OCR (common_old.onnx)",
            |p| OcrEngine::load_builtin(p, false, cfg.norm_zero_one, session_opts),
        )?
        .map(Arc::new);

        let ocr_beta = load_optional_model(
            cfg.beta,
            cfg.beta_model.as_deref(),
            &cfg.models_dir.join("common.onnx"),
            "beta OCR (common.onnx)",
            |p| OcrEngine::load_builtin(p, true, cfg.norm_zero_one, session_opts),
        )?
        .map(Arc::new);

        let ocr_custom = match (&cfg.custom_model, &cfg.custom_charset) {
            (Some(model_p), Some(charset_p)) => {
                info!(
                    model = %model_p.display(),
                    charset = %charset_p.display(),
                    "loading custom OCR model"
                );
                Some(Arc::new(OcrEngine::load_custom(
                    model_p,
                    charset_p,
                    session_opts,
                )?))
            }
            (Some(_), None) => {
                return Err(AppError::Model(
                    "--custom-model requires --custom-charset to be specified".into(),
                ));
            }
            (None, Some(_)) => {
                return Err(AppError::Model(
                    "--custom-charset requires --custom-model to be specified".into(),
                ));
            }
            (None, None) => None,
        };

        let detection = load_optional_model(
            cfg.det,
            cfg.det_model.as_deref(),
            &cfg.models_dir.join("common_det.onnx"),
            "target detection (common_det.onnx)",
            |p| DetectionEngine::load(p, session_opts),
        )?
        .map(Arc::new);

        if ocr_default.is_none() && ocr_beta.is_none() && ocr_custom.is_none() && detection.is_none()
        {
            warn!(
                models_dir = %cfg.models_dir.display(),
                "no ONNX models were loaded; only slide_match and slide_comparison endpoints will be active"
            );
        }

        let effective_default = match cfg.default_model {
            DefaultOcrModel::Custom if ocr_custom.is_some() => DefaultOcrModel::Custom,
            DefaultOcrModel::Beta if ocr_beta.is_some() => DefaultOcrModel::Beta,
            DefaultOcrModel::Default if ocr_default.is_some() => DefaultOcrModel::Default,
            requested => {
                if ocr_custom.is_some() && requested == DefaultOcrModel::Custom {
                    DefaultOcrModel::Custom
                } else if ocr_default.is_some() {
                    DefaultOcrModel::Default
                } else if ocr_beta.is_some() {
                    DefaultOcrModel::Beta
                } else if ocr_custom.is_some() {
                    DefaultOcrModel::Custom
                } else {
                    requested
                }
            }
        };

        Ok(Self {
            ocr_default,
            ocr_beta,
            ocr_custom,
            detection,
            default_model: effective_default,
            norm_zero_one: cfg.norm_zero_one,
            image_limits: ImageLimits {
                max_bytes: cfg.max_image_bytes,
                max_side: cfg.max_image_side,
            },
            api_key: cfg.api_key.clone().filter(|k| !k.is_empty()),
            default_charset_range: RwLock::new(None),
        })
    }

    pub fn select_ocr(
        &self,
        model: Option<DefaultOcrModel>,
        beta_flag: Option<bool>,
    ) -> AppResult<Arc<OcrEngine>> {
        let target = if let Some(m) = model {
            m
        } else if beta_flag == Some(true) {
            DefaultOcrModel::Beta
        } else if beta_flag == Some(false) {
            DefaultOcrModel::Default
        } else {
            self.default_model
        };

        match target {
            DefaultOcrModel::Default => self.ocr_default.clone().ok_or_else(|| {
                AppError::ModelUnavailable(
                    "default OCR model (common_old.onnx) is not loaded".into(),
                )
            }),
            DefaultOcrModel::Beta => self.ocr_beta.clone().ok_or_else(|| {
                AppError::ModelUnavailable("beta OCR model (common.onnx) is not loaded".into())
            }),
            DefaultOcrModel::Custom => self.ocr_custom.clone().ok_or_else(|| {
                AppError::ModelUnavailable("custom OCR model is not loaded".into())
            }),
        }
    }

    pub fn detection_engine(&self) -> AppResult<Arc<DetectionEngine>> {
        self.detection.clone().ok_or_else(|| {
            AppError::ModelUnavailable("detection model (common_det.onnx) is not loaded".into())
        })
    }

    pub fn current_default_range(&self) -> Option<CharsetRangeSpec> {
        self.default_charset_range
            .read()
            .ok()
            .and_then(|g| g.clone())
    }

    pub fn set_default_range(&self, spec: Option<CharsetRangeSpec>) -> AppResult<()> {
        if let Some(ref s) = spec {
            // Validate against at least one loaded OCR engine if any is present.
            if let Some(ref e) = self.ocr_default {
                e.validate_range(s)?;
            } else if let Some(ref e) = self.ocr_beta {
                e.validate_range(s)?;
            } else if let Some(ref e) = self.ocr_custom {
                e.validate_range(s)?;
            }
        }
        let mut guard = self
            .default_charset_range
            .write()
            .map_err(|_| AppError::Internal("charset range lock poisoned".into()))?;
        *guard = spec;
        Ok(())
    }

    pub fn models_status(&self) -> ModelsStatus {
        ModelsStatus {
            ocr_default: self
                .ocr_default
                .as_deref()
                .map(LoadedModelSummary::from_ocr)
                .unwrap_or_else(LoadedModelSummary::absent),
            ocr_beta: self
                .ocr_beta
                .as_deref()
                .map(LoadedModelSummary::from_ocr)
                .unwrap_or_else(LoadedModelSummary::absent),
            ocr_custom: self
                .ocr_custom
                .as_deref()
                .map(LoadedModelSummary::from_ocr)
                .unwrap_or_else(LoadedModelSummary::absent),
            detection: self
                .detection
                .as_deref()
                .map(LoadedModelSummary::from_det)
                .unwrap_or_else(LoadedModelSummary::absent),
            slide: true,
        }
    }
}

fn load_optional_model<T, F>(
    enabled: bool,
    explicit_path: Option<&Path>,
    default_path: &Path,
    label: &str,
    loader: F,
) -> AppResult<Option<T>>
where
    F: FnOnce(&Path) -> AppResult<T>,
{
    if let Some(path) = explicit_path {
        if !path.exists() {
            return Err(AppError::Model(format!(
                "explicit {label} path does not exist: {}",
                path.display()
            )));
        }
        info!(model = label, path = %path.display(), "loading model");
        return loader(path).map(Some);
    }

    if !enabled {
        info!(model = label, "disabled by configuration");
        return Ok(None);
    }

    let path: PathBuf = default_path.to_path_buf();
    if !path.exists() {
        warn!(
            model = label,
            path = %path.display(),
            "model file not found in models dir; skipping"
        );
        return Ok(None);
    }

    info!(model = label, path = %path.display(), "loading model");
    loader(&path).map(Some)
}
