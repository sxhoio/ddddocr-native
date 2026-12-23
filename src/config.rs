use clap::{Parser, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DefaultOcrModel {
    Default,
    Beta,
    Custom,
}

impl std::fmt::Display for DefaultOcrModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Default => write!(f, "default"),
            Self::Beta => write!(f, "beta"),
            Self::Custom => write!(f, "custom"),
        }
    }
}

#[derive(Debug, Clone, Parser)]
#[command(
    name = "ddddocr-api",
    version,
    about = "Standalone Rust binary API server for DdddOcr (OCR, detection, and slide captcha)"
)]
pub struct Config {
    /// Listen host address
    #[arg(long, env = "DDDDOCR_HOST", default_value = "0.0.0.0")]
    pub host: String,

    /// Listen TCP port
    #[arg(short, long, env = "DDDDOCR_PORT", default_value_t = 8080)]
    pub port: u16,

    /// External directory containing ONNX model files (common_old.onnx, common.onnx, common_det.onnx)
    #[arg(long, env = "DDDDOCR_MODELS_DIR", default_value = "./models")]
    pub models_dir: PathBuf,

    /// Enable default OCR model (common_old.onnx)
    #[arg(long, env = "DDDDOCR_OCR", default_value_t = true, action = clap::ArgAction::Set)]
    pub ocr: bool,

    /// Enable beta OCR model (common.onnx)
    #[arg(long, env = "DDDDOCR_BETA", default_value_t = true, action = clap::ArgAction::Set)]
    pub beta: bool,

    /// Enable target detection model (common_det.onnx)
    #[arg(long, env = "DDDDOCR_DET", default_value_t = true, action = clap::ArgAction::Set)]
    pub det: bool,

    /// Explicit path override for default OCR ONNX model (fails if missing)
    #[arg(long, env = "DDDDOCR_OCR_MODEL")]
    pub ocr_model: Option<PathBuf>,

    /// Explicit path override for beta OCR ONNX model (fails if missing)
    #[arg(long, env = "DDDDOCR_BETA_MODEL")]
    pub beta_model: Option<PathBuf>,

    /// Explicit path override for target detection ONNX model (fails if missing)
    #[arg(long, env = "DDDDOCR_DET_MODEL")]
    pub det_model: Option<PathBuf>,

    /// Path to a custom dddd_trainer ONNX model (requires --custom-charset)
    #[arg(long, env = "DDDDOCR_CUSTOM_MODEL")]
    pub custom_model: Option<PathBuf>,

    /// Path to the JSON charset file for --custom-model
    #[arg(long, env = "DDDDOCR_CUSTOM_CHARSET")]
    pub custom_charset: Option<PathBuf>,

    /// Default OCR model used when a request does not specify one
    #[arg(long, env = "DDDDOCR_DEFAULT_MODEL", value_enum, default_value_t = DefaultOcrModel::Default)]
    pub default_model: DefaultOcrModel,

    /// Use [0, 1] normalization instead of canonical [-1, 1] for built-in OCR models (legacy v1.6 compat)
    #[arg(long, env = "DDDDOCR_NORM_ZERO_ONE", default_value_t = false, action = clap::ArgAction::Set)]
    pub norm_zero_one: bool,

    /// Number of ONNX Runtime intra-op threads per session (0 = ORT default)
    #[arg(long, env = "DDDDOCR_INTRA_THREADS", default_value_t = 0)]
    pub intra_threads: usize,

    /// Number of ONNX Runtime inter-op threads per session (0 = ORT default)
    #[arg(long, env = "DDDDOCR_INTER_THREADS", default_value_t = 1)]
    pub inter_threads: usize,

    /// Number of concurrent ONNX Runtime sessions pooled per loaded model
    #[arg(long, env = "DDDDOCR_POOL_SIZE", default_value_t = 1)]
    pub pool_size: usize,

    /// Maximum raw bytes allowed per input image (default: 8 MiB)
    #[arg(long, env = "DDDDOCR_MAX_IMAGE_BYTES", default_value_t = 8 * 1024 * 1024)]
    pub max_image_bytes: usize,

    /// Maximum pixel dimension (width or height) allowed per input image
    #[arg(long, env = "DDDDOCR_MAX_IMAGE_SIDE", default_value_t = 4096)]
    pub max_image_side: u32,

    /// Maximum HTTP request body size in bytes (default: 24 MiB to accommodate base64/2-image requests)
    #[arg(long, env = "DDDDOCR_MAX_BODY_BYTES", default_value_t = 24 * 1024 * 1024)]
    pub max_body_bytes: usize,

    /// Optional API key required via `Authorization: Bearer <key>` or `X-API-Key: <key>`
    #[arg(long, env = "DDDDOCR_API_KEY")]
    pub api_key: Option<String>,

    /// Log filter directive (overridden by RUST_LOG if set)
    #[arg(long, env = "DDDDOCR_LOG_LEVEL", default_value = "info")]
    pub log_level: String,

    /// Probe http://127.0.0.1:<port>/health and exit 0 if HTTP 200 (for scratch container HEALTHCHECK)
    #[arg(long, default_value_t = false)]
    pub healthcheck: bool,
}
