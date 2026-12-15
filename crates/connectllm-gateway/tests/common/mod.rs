//! Helpers shared by the gateway's integration tests.
#![allow(dead_code)]

use connectllm_gateway::{AuditLedger, LedgerKey};
use serde_json::Value;
use std::net::SocketAddr;

pub(crate) fn mem_ledger() -> AuditLedger {
    AuditLedger::open_in_memory(LedgerKey::generate().unwrap()).unwrap()
}

pub(crate) async fn read_body_text(resp: axum::response::Response) -> String {
    let bytes = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

pub(crate) async fn read_body_json(resp: axum::response::Response) -> Value {
    serde_json::from_str(&read_body_text(resp).await).unwrap()
}

/// Serves `app` on a loopback port as a stand-in upstream provider.
pub(crate) async fn spawn_upstream(app: axum::Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    addr
}
