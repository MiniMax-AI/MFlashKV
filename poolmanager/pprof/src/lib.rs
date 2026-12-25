//! Shared jemalloc allocator & HTTP heap pprof (`/debug/pprof/heap`) support for
//! both `pm-server` and `pm-client`.
//!
//! # Usage
//! 1. In a binary crate (`pm_server` or a Rust client), install jemalloc + profiling config:
//!    ```rust,ignore
//!    pm_pprof::setup_jemalloc!();
//!    ```
//! 2. Start the HTTP pprof endpoint on a Tokio runtime:
//!    ```rust,ignore
//!    let bound = pm_pprof::spawn_pprof_server("127.0.0.1:19529").await?;
//!    ```
//! 3. Dump and inspect heap profile on Linux:
//!    ```bash
//!    curl -sS http://127.0.0.1:19529/debug/pprof/heap > heap.pb.gz
//!    PPROF_BINARY_PATH=/path/to/binary pprof -http :8080 -symbolize=local heap.pb.gz
//!    ```

use std::{net::SocketAddr, result::Result as StdResult};

use anyhow::{Context, Result};
use axum::{http::StatusCode, routing, Router};
use tokio::net::TcpListener;

#[cfg(target_os = "linux")]
use anyhow::{anyhow, bail};
#[cfg(target_os = "linux")]
use axum::response::{IntoResponse, Response};
#[cfg(target_os = "linux")]
use jemalloc_pprof::{JemallocProfCtl, PROF_CTL};

#[cfg(not(target_env = "msvc"))]
pub use tikv_jemallocator::Jemalloc;

/// Install `tikv_jemallocator::Jemalloc` as `#[global_allocator]` and export
/// `malloc_conf` with heap profiling enabled (`lg_prof_sample:19` = 512 KiB).
#[macro_export]
macro_rules! setup_jemalloc {
    () => {
        #[cfg(not(target_env = "msvc"))]
        #[global_allocator]
        static PM_GLOBAL_ALLOCATOR: $crate::Jemalloc = $crate::Jemalloc;

        #[cfg(target_os = "linux")]
        #[allow(non_upper_case_globals)]
        #[export_name = "malloc_conf"]
        pub static malloc_conf: &[u8] = b"prof:true,prof_active:true,lg_prof_sample:19,background_thread:true,dirty_decay_ms:5000,muzzy_decay_ms:10000\0";
    };
}

/// Bind a TCP listener for the HTTP pprof server.
pub async fn get_listener(addr: &str) -> Result<TcpListener> {
    TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind pprof listener on {addr}"))
}

/// Serve `/debug/pprof/heap` and `/healthz` on the provided `TcpListener`.
pub async fn serve(listener: TcpListener) -> Result<()> {
    let app = Router::new()
        .route("/debug/pprof/heap", routing::get(handle_get_heap))
        .route("/healthz", routing::get(|| async { "ok\n" }));

    axum::serve(listener, app).await?;
    Ok(())
}

/// Bind and spawn the HTTP pprof server onto the current Tokio runtime.
pub async fn spawn_pprof_server(addr: &str) -> Result<SocketAddr> {
    let listener = get_listener(addr).await?;
    let bound = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(e) = serve(listener).await {
            eprintln!("[pm_pprof] server exited: {e:#}");
        }
    });
    Ok(bound)
}

#[cfg(target_os = "linux")]
pub async fn handle_get_heap() -> StdResult<Vec<u8>, AppError> {
    let prof_ctl = PROF_CTL
        .as_ref()
        .ok_or_else(|| anyhow!("jemalloc profiling controller unavailable"))?;
    let mut prof_ctl = prof_ctl.lock().await;
    require_profiling_activated(&prof_ctl)?;
    let pprof = prof_ctl.dump_pprof()?;
    Ok(pprof)
}

#[cfg(target_os = "linux")]
fn require_profiling_activated(prof_ctl: &JemallocProfCtl) -> Result<()> {
    if prof_ctl.activated() {
        Ok(())
    } else {
        bail!("heap profiling not activated: {}", StatusCode::FORBIDDEN)
    }
}

#[cfg(not(target_os = "linux"))]
pub async fn handle_get_heap() -> StdResult<Vec<u8>, (StatusCode, &'static str)> {
    Err((
        StatusCode::NOT_IMPLEMENTED,
        "jemalloc heap pprof is only supported on Linux",
    ))
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct AppError(anyhow::Error);

#[cfg(target_os = "linux")]
impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("pprof error: {}", self.0),
        )
            .into_response()
    }
}

#[cfg(target_os = "linux")]
impl<E> From<E> for AppError
where
    E: Into<anyhow::Error>,
{
    fn from(err: E) -> Self {
        Self(err.into())
    }
}
