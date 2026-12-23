pub mod handlers;
pub mod openapi;
pub mod schemas;

use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::header::AUTHORIZATION;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use crate::api::handlers::AppState;
use crate::error::AppError;

pub fn build_router(state: AppState, max_body_bytes: usize) -> Router {
    let public_routes = Router::new()
        .route("/", get(handlers::index))
        .route("/health", get(handlers::health))
        .route("/docs", get(handlers::docs))
        .route("/openapi.json", get(handlers::openapi_spec));

    let api_routes = Router::new()
        .route("/config", get(handlers::config_info))
        .route("/ocr", post(handlers::ocr))
        .route("/ocr/file", post(handlers::ocr_file))
        .route("/det", post(handlers::detection))
        .route("/detection", post(handlers::detection))
        .route("/det/file", post(handlers::detection_file))
        .route("/slide_match", post(handlers::slide_match))
        .route("/slide_comparison", post(handlers::slide_comparison))
        .route("/set_charset_range", post(handlers::set_charset_range))
        .layer(middleware::from_fn_with_state(state.clone(), auth_middleware));

    public_routes
        .merge(api_routes)
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn auth_middleware(State(state): State<AppState>, req: Request, next: Next) -> Response {
    let Some(expected) = state.api_key.as_deref() else {
        return next.run(req).await;
    };

    let bearer = req
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .map(str::trim);

    let header_key = req
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim);

    if bearer.is_some_and(|k| constant_time_eq(k.as_bytes(), expected.as_bytes()))
        || header_key.is_some_and(|k| constant_time_eq(k.as_bytes(), expected.as_bytes()))
    {
        next.run(req).await
    } else {
        AppError::Unauthorized("missing or invalid API key".into()).into_response()
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
