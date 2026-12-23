mod api;
mod config;
mod engine;
mod error;

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use tokio::net::TcpListener;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use crate::config::Config;
use crate::engine::EngineRegistry;

fn main() {
    let cfg = Config::parse();
    if cfg.healthcheck {
        std::process::exit(run_healthcheck(cfg.port));
    }

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("failed to build tokio runtime: {e}");
            std::process::exit(1);
        }
    };
    rt.block_on(run_server(cfg));
}

fn run_healthcheck(port: u16) -> i32 {
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let timeout = Duration::from_secs(3);
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, timeout) else {
        return 1;
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let req = format!("GET /health HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return 1;
    }
    let mut buf = [0u8; 64];
    let Ok(n) = stream.read(&mut buf) else {
        return 1;
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    let status_line = head.lines().next().unwrap_or("");
    if status_line.contains(" 200 ") || status_line.ends_with(" 200") {
        0
    } else {
        1
    }
}

async fn run_server(cfg: Config) {
    init_tracing(&cfg.log_level);

    info!(
        version = env!("CARGO_PKG_VERSION"),
        models_dir = %cfg.models_dir.display(),
        pool_size = cfg.pool_size.max(1),
        intra_threads = cfg.intra_threads,
        inter_threads = cfg.inter_threads,
        norm = if cfg.norm_zero_one { "[0,1]" } else { "[-1,1]" },
        "initializing ddddocr-api"
    );

    let registry = match EngineRegistry::load_from_config(&cfg) {
        Ok(r) => Arc::new(r),
        Err(e) => {
            error!(error = %e, "failed to initialize engines");
            std::process::exit(1);
        }
    };

    let status = registry.models_status();
    info!(
        ocr_default = status.ocr_default.loaded,
        ocr_beta = status.ocr_beta.loaded,
        ocr_custom = status.ocr_custom.loaded,
        detection = status.detection.loaded,
        default_model = %registry.default_model,
        auth_enabled = registry.api_key.is_some(),
        "engines ready"
    );

    let app = api::build_router(registry, cfg.max_body_bytes);
    let addr_str = format!("{}:{}", cfg.host, cfg.port);
    let listener = match TcpListener::bind(&addr_str).await {
        Ok(l) => l,
        Err(e) => {
            error!(addr = %addr_str, error = %e, "failed to bind TCP listener");
            std::process::exit(1);
        }
    };

    let local_addr: SocketAddr = listener
        .local_addr()
        .unwrap_or_else(|_| SocketAddr::from(([0, 0, 0, 0], cfg.port)));
    info!(addr = %local_addr, docs = %format!("http://{local_addr}/docs"), "ddddocr-api listening");

    if let Err(e) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        error!(error = %e, "HTTP server exited with error");
        std::process::exit(1);
    }

    info!("ddddocr-api shut down cleanly");
}

fn init_tracing(default_level: &str) {
    // Silence ONNX Runtime's benign VerifyOutputSizes warning on ddddocr models ({1,-1} vs {seq,1,8210}).
    let fallback = format!("{default_level},ort=error,ort_sys=error");
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(fallback));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .compact()
        .init();
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => info!("received SIGINT, shutting down"),
        _ = terminate => info!("received SIGTERM, shutting down"),
    }
}
